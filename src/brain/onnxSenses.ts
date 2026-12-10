/**
 * Flagship Pretrained ONNX Sensory & Offline Voice Manager (Dual WebGPU + WebNN + WASM Web Worker)
 * ------------------------------------------------------------------------------------------------
 * Runs ALL @huggingface/transformers ONNX models strictly inside a dedicated Web Worker:
 *  - Semantic Ears (1024-dim unified): MiniLM (22M · 384d) | BGE-Base (109M · 768d) | BGE-Large (335M · 1024d)
 *  - Visual Eyes (768-dim unified): CLIP-B/32 (151M · 512d) | CLIP-B/16 (150M · 512d) | CLIP-L/14 (428M · 768d)
 *  - Offline Voice Generator (ALWAYS runs WITH Mi's ~9.2M Neural + Ears + Eyes):
 *      Built-In Fast Neural Voice | SmolLM2-360M | Qwen2.5-0.5B | Qwen3-0.6B | Gemma 3 1B
 *  - Dual WebGPU + WebNN Backend Engine with 6-option Compute Backend selector, real hardware probing,
 *    per-model ordered fallback, confirmed active backend/dtype/speed tracking, and 60-entry Runtime Log.
 */

import {
  cleanPartialOrphanedCache,
  deleteModelFromTransformersCache,
  inspectTransformersCache,
  summarizeCacheEntries,
  type CachedModelSummary,
  type StorageEstimateInfo,
  type TransformersCacheReport,
} from './onnxCacheInspector';

export {
  cleanPartialOrphanedCache,
  deleteModelFromTransformersCache,
  inspectTransformersCache,
  type CachedModelSummary,
  type StorageEstimateInfo,
  type TransformersCacheReport,
};

export const EARS_EMBED_DIM = 1024;
export const EYES_EMBED_DIM = 768;

export const EARS_MINILM_MODEL_ID = 'Xenova/all-MiniLM-L6-v2';
export const EARS_BGE_MODEL_ID = 'Xenova/bge-base-en-v1.5';
export const EARS_BGE_LARGE_MODEL_ID = 'Xenova/bge-large-en-v1.5';
export const EARS_MODEL_ID = EARS_BGE_MODEL_ID;

export const EYES_CLIP_B32_MODEL_ID = 'Xenova/clip-vit-base-patch32';
export const EYES_CLIP_B16_MODEL_ID = 'Xenova/clip-vit-base-patch16';
export const EYES_CLIP_L14_MODEL_ID = 'Xenova/clip-vit-large-patch14';
export const EYES_MODEL_ID = EYES_CLIP_B16_MODEL_ID;

export type ComputeBackendPref =
  | 'auto'
  | 'experimental_webnn'
  | 'webgpu'
  | 'webnn_npu'
  | 'webnn_gpu'
  | 'wasm';

export type OnnxRuntimeBackend = 'webgpu' | 'webnn-npu' | 'webnn-gpu' | 'wasm';
export type OnnxBackendDevice = OnnxRuntimeBackend | 'fallback';

export type EarsModelVariant = 'minilm' | 'bge_base' | 'bge_large';
export type EyesModelVariant = 'clip_b32' | 'clip_b16' | 'clip_l14';
export type LocalLlmModelId = 'none' | 'smollm2' | 'qwen25' | 'qwen3' | 'gemma3';

export interface WebGpuProbeInfo {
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

export interface WebNnDeviceProbe {
  available: boolean;
  error: string | null;
}

export interface WebNnProbeInfo {
  supported: boolean;
  npu: WebNnDeviceProbe;
  gpu: WebNnDeviceProbe;
  cpu: WebNnDeviceProbe;
  androidLiteRtNote: boolean;
}

export interface HardwareProbeReport {
  probedAt: number;
  webgpu: WebGpuProbeInfo;
  webnn: WebNnProbeInfo;
  userAgent: string;
}

export interface RuntimeLogEntry {
  id: number;
  ts: number;
  level: 'info' | 'ok' | 'warn' | 'error';
  category: 'HW' | 'EARS' | 'EYES' | 'LLM' | 'CACHE';
  message: string;
}

export const COMPUTE_BACKEND_OPTIONS: ReadonlyArray<{
  id: ComputeBackendPref;
  label: string;
}> = [
  { id: 'auto', label: 'Auto · Best Speed (WebGPU → WebNN-GPU → WASM)' },
  {
    id: 'experimental_webnn',
    label: 'Experimental · Try WebNN First (WebNN-NPU → WebNN-GPU → WebGPU → WASM)',
  },
  { id: 'webgpu', label: 'WebGPU Only (GPU)' },
  { id: 'webnn_npu', label: 'WebNN-NPU Forced (with logged fallback)' },
  { id: 'webnn_gpu', label: 'WebNN-GPU Forced (with logged fallback)' },
  { id: 'wasm', label: 'WASM CPU Only' },
];

export const EARS_MODEL_OPTIONS: ReadonlyArray<{
  id: EarsModelVariant;
  label: string;
  shortLabel: string;
  modelId: string;
  nativeDim: number;
  approxSizeMb: number;
}> = [
  {
    id: 'minilm',
    label: 'Light Ears · MiniLM (22M · 384-dim)',
    shortLabel: 'MiniLM 22M',
    modelId: EARS_MINILM_MODEL_ID,
    nativeDim: 384,
    approxSizeMb: 23,
  },
  {
    id: 'bge_base',
    label: 'Dense Ears · BGE-Base (109M · 768-dim)',
    shortLabel: 'BGE-Base 109M',
    modelId: EARS_BGE_MODEL_ID,
    nativeDim: 768,
    approxSizeMb: 109,
  },
  {
    id: 'bge_large',
    label: 'Flagship Ears · BGE-Large (335M · 1024-dim · S25 Ultra)',
    shortLabel: 'BGE-Large 335M',
    modelId: EARS_BGE_LARGE_MODEL_ID,
    nativeDim: 1024,
    approxSizeMb: 335,
  },
];

export const EYES_MODEL_OPTIONS: ReadonlyArray<{
  id: EyesModelVariant;
  label: string;
  shortLabel: string;
  modelId: string;
  nativeDim: number;
  approxSizeMb: number;
}> = [
  {
    id: 'clip_b32',
    label: 'Standard Eyes · CLIP-Base-Patch32 (151M · 512-dim)',
    shortLabel: 'CLIP-B/32 151M',
    modelId: EYES_CLIP_B32_MODEL_ID,
    nativeDim: 512,
    approxSizeMb: 151,
  },
  {
    id: 'clip_b16',
    label: 'Sharp Sketch Eyes · CLIP-Base-Patch16 (150M · 4x Finer Grid · Recommended)',
    shortLabel: 'CLIP-B/16 150M',
    modelId: EYES_CLIP_B16_MODEL_ID,
    nativeDim: 512,
    approxSizeMb: 150,
  },
  {
    id: 'clip_l14',
    label: 'Flagship Eyes · CLIP-Large-Patch14 (428M · 768-dim · 16x16 Ultra-Fine)',
    shortLabel: 'CLIP-L/14 428M',
    modelId: EYES_CLIP_L14_MODEL_ID,
    nativeDim: 768,
    approxSizeMb: 428,
  },
];

export const LOCAL_LLM_OPTIONS: ReadonlyArray<{
  id: LocalLlmModelId;
  label: string;
  modelId: string;
  approxSizeMb: number;
  dtype: string;
  description: string;
}> = [
  {
    id: 'none',
    label: 'Built-In Fast Neural Voice (Lightest · Instant)',
    modelId: 'local-neural-9.2m',
    approxSizeMb: 0,
    dtype: 'fp32',
    description: 'Zero extra download — instant grounded replies from Mi’s ~9.2M 4-tier brain & 3D World Model.',
  },
  {
    id: 'smollm2',
    label: '+ SmolLM2-360M Voice (q4 · ~220 MB)',
    modelId: 'HuggingFaceTB/SmolLM2-360M-Instruct',
    approxSizeMb: 220,
    dtype: 'q4',
    description: 'Compact frozen local voice running alongside Mi’s 9.2M neural brain, Ears & Eyes.',
  },
  {
    id: 'qwen25',
    label: '+ Qwen2.5-0.5B Voice (q4f16/q4 · ~480 MB)',
    modelId: 'onnx-community/Qwen2.5-0.5B-Instruct',
    approxSizeMb: 480,
    dtype: 'q4f16',
    description: 'Warm, crisp offline conversational voice grounded in Mi’s 3D world & memories.',
  },
  {
    id: 'qwen3',
    label: '+ Qwen3-0.6B Voice (Recommended · S25 Ultra · ~520 MB)',
    modelId: 'onnx-community/Qwen3-0.6B-ONNX',
    approxSizeMb: 520,
    dtype: 'q4f16',
    description: 'Next-gen Qwen3 voice with thinking stripped cleanly for cozy comic speech bubbles.',
  },
  {
    id: 'gemma3',
    label: '+ Gemma 3 1B Voice (Flagship · 12GB RAM · ~850 MB)',
    modelId: 'onnx-community/gemma-3-1b-it-ONNX-GQA',
    approxSizeMb: 850,
    dtype: 'q4',
    description: 'Flagship 1B local voice (safe q4 on WebGPU/WASM to prevent bf16 overflow) for rich dialogue.',
  },
];

export type OnnxSenseStatus =
  | 'not_downloaded'
  | 'cached_on_disk'
  | 'loading_cache'
  | 'downloading'
  | 'ready'
  | 'error';

export interface OnnxSenseState {
  id: 'ears' | 'eyes' | 'llm';
  label: string;
  modelId: string;
  approxSizeMb: number;
  status: OnnxSenseStatus;
  progress: number; // 0..100
  loadedBytes: number;
  totalBytes: number;
  cachedSizeMb: number;
  cachedDtypes: string[];
  isPartialCache: boolean;
  device: OnnxBackendDevice;
  dtype: string;
  loadTimeMs: number;
  lastLatencyMs: number;
  lastTokensPerSec: number | null;
  error: string | null;
  activeFile: string;
}

export interface OnnxSensesSnapshot {
  ears: OnnxSenseState;
  eyes: OnnxSenseState;
  llm: OnnxSenseState;
  computeBackend: ComputeBackendPref;
  autoLoadCachedSenses: boolean;
  storagePersisted: boolean | null;
  cacheReport: TransformersCacheReport;
  webgpuAvailable: boolean;
  gpuAdapterName: string;
  hardware: HardwareProbeReport;
  runtimeLogs: RuntimeLogEntry[];
  activeBackend: OnnxRuntimeBackend;
  estimatedLoadedRamMb: number;
  earsVariant: EarsModelVariant;
  eyesVariant: EyesModelVariant;
  localLlmModel: LocalLlmModelId;
  workerMode: 'worker' | 'fallback';
}

export interface ClipSketchScoreResult {
  vector: Float32Array;
  scores: Array<{ label: string; score: number }>;
  backend: 'onnx' | 'fallback';
  device: OnnxBackendDevice;
  latencyMs: number;
}

const PREF_KEY = 'mi_onnx_model_prefs_v3';
const MAX_RUNTIME_LOGS = 60;

/**
 * Pure ordered backend fallback chain resolver for all 6 Compute Backend preferences.
 * When `hw` is provided, unavailable backends are filtered out cleanly (except `wasm`).
 */
export function buildBackendFallbackChain(
  pref: ComputeBackendPref,
  hw?: Pick<HardwareProbeReport, 'webgpu' | 'webnn'>,
): OnnxRuntimeBackend[] {
  const canonical: OnnxRuntimeBackend[] =
    pref === 'wasm'
      ? ['wasm']
      : pref === 'webgpu'
        ? ['webgpu']
        : pref === 'experimental_webnn'
          ? ['webnn-npu', 'webnn-gpu', 'webgpu', 'wasm']
          : pref === 'webnn_npu'
            ? ['webnn-npu', 'webnn-gpu', 'webgpu', 'wasm']
            : pref === 'webnn_gpu'
              ? ['webnn-gpu', 'webgpu', 'wasm']
              : ['webgpu', 'webnn-gpu', 'wasm'];

  if (!hw) return canonical;

  const isAvailable = (b: OnnxRuntimeBackend): boolean => {
    if (b === 'wasm') return true;
    if (b === 'webgpu') return hw.webgpu.available;
    if (b === 'webnn-npu') return hw.webnn.supported && hw.webnn.npu.available;
    if (b === 'webnn-gpu') return hw.webnn.supported && hw.webnn.gpu.available;
    return false;
  };

  if (pref === 'webgpu') {
    return hw.webgpu.available ? ['webgpu'] : [];
  }

  const filtered = canonical.filter(isAvailable);
  return filtered.length > 0 ? filtered : ['wasm'];
}

export function formatBackendLabel(dev: OnnxBackendDevice): string {
  switch (dev) {
    case 'webgpu':
      return 'WebGPU';
    case 'webnn-npu':
      return 'WebNN-NPU';
    case 'webnn-gpu':
      return 'WebNN-GPU';
    case 'wasm':
      return 'WASM CPU';
    default:
      return 'Local TS';
  }
}

export function formatRuntimeLogLine(entry: RuntimeLogEntry): string {
  const d = new Date(entry.ts);
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  const ss = String(d.getSeconds()).padStart(2, '0');
  return `[${hh}:${mm}:${ss}] [${entry.category}] ${entry.message}`;
}

function createEmptyHardwareReport(): HardwareProbeReport {
  return {
    probedAt: 0,
    webgpu: {
      available: false,
      vendor: '',
      architecture: '',
      device: '',
      description: '',
      adapterName: '',
      isFallbackAdapter: false,
      shaderF16: false,
      error: null,
    },
    webnn: {
      supported: false,
      npu: { available: false, error: null },
      gpu: { available: false, error: null },
      cpu: { available: false, error: null },
      androidLiteRtNote: false,
    },
    userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : '',
  };
}

function hashStr32(str: string, seed = 2166136261): number {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h;
}

function l2Normalize(vec: Float32Array): Float32Array {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  if (sumSq > 1e-10) {
    const inv = 1 / Math.sqrt(sumSq);
    for (let i = 0; i < vec.length; i++) vec[i] *= inv;
  }
  return vec;
}

export function adaptEmbeddingDimension(
  raw: ArrayLike<number>,
  targetDim: number,
): Float32Array {
  const out = new Float32Array(targetDim);
  const n = Math.min(raw.length, targetDim);
  for (let i = 0; i < n; i++) out[i] = Number(raw[i]) || 0;
  return l2Normalize(out);
}

export function cleanOfflineLlmSpeech(raw: string): string {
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

const SEMANTIC_STEM_ALIASES: ReadonlyArray<[RegExp, string]> = [
  [/\b(carousel|spinny|spinning|merry[\s-]?go[\s-]?round|music[\s-]?box|striped|red[\s-]?and[\s-]?white|crank|wind[\s-]?up|waltz)\b/gi, ' __OBJ_CAROUSEL__ '],
  [/\b(gazebo|pavilion|lantern[\s-]?roof|canopy|octagonal|roof|pergola|shelter)\b/gi, ' __OBJ_GAZEBO__ __SIT_BENCH__ '],
  [/\b(dark|dim|gloomy|shadow|cant see|can't see|hard to see|turn on light|lantern|lamp|streetlamp|glow|bright)\b/gi, ' __LIGHT_LAMP__ '],
  [/\b(chime|wind[\s-]?chime|tree|sakura|branch|shiny tubes|ring|ting)\b/gi, ' __CHIME_TREE__ '],
  [/\b(boat|puddle|splash|sail|sailboat|water|pond|origami)\b/gi, ' __BOAT_PUDDLE__ '],
  [/\b(sprout|plant|seedling|pot|watering|watering[\s-]?can)\b/gi, ' __SPROUT_PLANT__ '],
  [/\b(garden|flower[\s-]?patch|flowers|bloom|blossom|daisy|rose|petal[\s-]?bed)\b/gi, ' __OBJ_GARDEN__ __CONCEPT_FLOWER__ '],
  [/\b(butterfly|butterflies|flutter|wings|moth|bug[\s-]?net|net)\b/gi, ' __OBJ_BUTTERFLY__ '],
  [/\b(ball|sphere|round|gray ball|white ball|bouncy|kick|roll)\b/gi, ' __OBJ_BALL__ '],
  [/\b(book|story|read|page|notebook|flip|sketchbook)\b/gi, ' __BOOK_STORY__ '],
  [/\b(sun|sky|cloud|moon|stars|horizon|crescent)\b/gi, ' __SUN_SKY__ '],
  [/\b(mail|letter|mailbox|postbox|post|message|note)\b/gi, ' __MAIL_NOTE__ '],
  [/\b(easel|canvas|painting|frame|stand)\b/gi, ' __OBJ_EASEL__ '],
  [/\b(draw|sketch|doodle|paint|scribble|illustrate)\b/gi, ' __SKETCH_DRAW__ '],
  [/\b(tic[\s-]?tac[\s-]?toe|noughts|crosses|xo|3x3|grid game)\b/gi, ' __TICTACTOE__ '],
  [/\b(beret|hat|sunhat|cap|hood)\b/gi, ' __HAT_BERET__ '],
  [/\b(sit|bench|rest|seat|wooden seat)\b/gi, ' __SIT_BENCH__ '],
  [/\b(rain|drizzle|wet|storm|drop|raindrop)\b/gi, ' __WEATHER_DRIZZLE__ '],
  [/\b(petal|blossom|sakura|pink)\b/gi, ' __WEATHER_PETALS__ '],
  [/\b(breeze|windy|clear|fresh)\b/gi, ' __WEATHER_BREEZE__ '],
  [/\b(morning|dawn|sunrise|early|daytime)\b/gi, ' __SKY_MORNING__ '],
  [/\b(golden|sunset|warm|afternoon|amber)\b/gi, ' __SKY_GOLDEN__ '],
  [/\b(twilight|night|evening|dusk|midnight|late)\b/gi, ' __SKY_TWILIGHT__ '],
  [/\b(cat|kitty|kitten|feline|meow)\b/gi, ' __CONCEPT_CAT__ '],
  [/\b(dog|puppy|pup|hound|woof)\b/gi, ' __CONCEPT_DOG__ '],
  [/\b(heart|love[\s-]?heart|valentine)\b/gi, ' __CONCEPT_HEART__ '],
  [/\b(smiley|smile|happy[\s-]?face|face)\b/gi, ' __CONCEPT_SMILEY__ '],
  [/\b(cup|teacup|mug|tea|coffee)\b/gi, ' __CONCEPT_CUP__ '],
  [/\b(music|musical|note|melody|song)\b/gi, ' __CONCEPT_MUSIC__ '],
  [/\b(love you|good girl|so cute|so sweet|proud of you|thank you|thanks|awesome|amazing|wonderful|adorable|best artist)\b/gi, ' __SENT_PRAISE__ '],
  [/\b(its okay|it's okay|gentle pats|you are safe|here with you|dont worry|don't worry|warm hug)\b/gi, ' __SENT_COMFORT__ '],
  [/\b(haha|hehe|lol|silly|goofy|tease|tickle|boop|gremlin|cheeky|funny)\b/gi, ' __SENT_PLAYFUL__ '],
  [/\b(stop doing|bad mi|don't cheat|dont cheat|cheating|cheat|annoying|rude|scold|play fair|follow the rules)\b/gi, ' __SENT_SCOLD__ '],
  [/\b(sad|lonely|miss you|tired|sigh|cry|alone|feeling down)\b/gi, ' __SENT_SAD__ '],
  [/\b(bye|goodbye|see you|goodnight|leaving|cya)\b/gi, ' __SENT_FAREWELL__ '],
];

export function computeFallbackTextEmbedding(rawText: string): Float32Array {
  const vec = new Float32Array(EARS_EMBED_DIM);
  let normalized = rawText
    .toLowerCase()
    .replace(/['’]/g, '')
    .replace(/[^a-z0-9\s_-]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!normalized) return vec;

  let extra = '';
  for (const [pattern, token] of SEMANTIC_STEM_ALIASES) {
    pattern.lastIndex = 0;
    if (pattern.test(normalized)) extra += token;
  }
  normalized = `${normalized} ${extra}`.trim();

  const tokens = normalized.split(' ').filter(Boolean);
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const isConcept = tok.startsWith('__') && tok.endsWith('__');
    const weight = isConcept ? 2.6 : 1.35;
    const h1 = hashStr32(tok, 2166136261);
    const h2 = hashStr32(tok, 0x9e3779b1);
    const h3 = hashStr32(tok, 0x7feb352d);
    vec[h1 % EARS_EMBED_DIM] += (h1 & 1 ? 1 : -1) * weight;
    vec[h2 % EARS_EMBED_DIM] += (h2 & 1 ? 1 : -1) * weight * 0.72;
    vec[h3 % EARS_EMBED_DIM] += (h3 & 1 ? 1 : -1) * weight * 0.45;

    if (i + 1 < tokens.length && !isConcept) {
      const bi = `${tok}_${tokens[i + 1]}`;
      const hb = hashStr32(bi, 0x85ebca6b);
      vec[hb % EARS_EMBED_DIM] += (hb & 1 ? 1 : -1) * 1.1;
    }

    if (!isConcept && tok.length >= 3) {
      const padded = `<${tok}>`;
      for (let c = 0; c <= padded.length - 3; c++) {
        const tri = padded.slice(c, c + 3);
        const hc = hashStr32(tri, 0xc2b2ae35);
        vec[hc % EARS_EMBED_DIM] += (hc & 1 ? 1 : -1) * 0.3;
      }
      for (let c = 0; c <= padded.length - 4; c++) {
        const quad = padded.slice(c, c + 4);
        const hq = hashStr32(quad, 0x27d4eb2f);
        vec[hq % EARS_EMBED_DIM] += (hq & 1 ? 1 : -1) * 0.24;
      }
    }
  }

  return l2Normalize(vec);
}

export function computeFallbackImageEmbedding(
  grid20x20: Float32Array,
  geom8: Float32Array,
): Float32Array {
  const vec = new Float32Array(EYES_EMBED_DIM);

  for (let i = 0; i < 400; i++) {
    vec[i] = (grid20x20[i] ?? 0) * 0.85;
  }

  for (let by = 0; by < 8; by++) {
    const y0 = Math.floor((by * 20) / 8);
    const y1 = Math.max(y0 + 1, Math.floor(((by + 1) * 20) / 8));
    for (let bx = 0; bx < 8; bx++) {
      const x0 = Math.floor((bx * 20) / 8);
      const x1 = Math.max(x0 + 1, Math.floor(((bx + 1) * 20) / 8));
      let sum = 0;
      let count = 0;
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          sum += grid20x20[y * 20 + x] ?? 0;
          count++;
        }
      }
      vec[400 + by * 8 + bx] = (count > 0 ? sum / count : 0) * 1.15;
    }
  }

  for (let y = 0; y < 20; y++) {
    let rowSum = 0;
    for (let x = 0; x < 20; x++) rowSum += grid20x20[y * 20 + x] ?? 0;
    vec[464 + y] = rowSum / 20;
  }

  for (let x = 0; x < 20; x++) {
    let colSum = 0;
    for (let y = 0; y < 20; y++) colSum += grid20x20[y * 20 + x] ?? 0;
    vec[484 + x] = colSum / 20;
  }

  for (let i = 0; i < 8; i++) {
    vec[504 + i] = (geom8[i] ?? 0) * 1.35;
  }

  for (let gy = 0; gy < 16; gy++) {
    const sy = Math.min(19, Math.floor((gy * 20) / 16));
    const syNext = Math.min(19, sy + 1);
    for (let gx = 0; gx < 16; gx++) {
      const sx = Math.min(19, Math.floor((gx * 20) / 16));
      const sxNext = Math.min(19, sx + 1);
      const v0 = grid20x20[sy * 20 + sx] ?? 0;
      const vx = grid20x20[sy * 20 + sxNext] ?? 0;
      const vy = grid20x20[syNext * 20 + sx] ?? 0;
      vec[512 + gy * 16 + gx] = (Math.abs(vx - v0) + Math.abs(vy - v0)) * 0.65;
    }
  }

  return l2Normalize(vec);
}

interface PendingRpc {
  resolve: (data: Record<string, unknown>) => void;
  reject: (err: Error) => void;
}

class OnnxSensesManager {
  private worker: Worker | null = null;
  private workerFailed = false;
  private nextRpcId = 1;
  private nextLogId = 1;
  private pending = new Map<number, PendingRpc>();
  private listeners = new Set<() => void>();
  private onEarsReadyHooks = new Set<() => void>();
  private onEarsChangedHooks = new Set<() => void>();
  private snapshotCache: OnnxSensesSnapshot | null = null;

  private computeBackend: ComputeBackendPref = 'auto';
  private autoLoadCachedSenses = true;
  private storagePersisted: boolean | null = null;
  private cacheReport: TransformersCacheReport = summarizeCacheEntries([], undefined, true);
  private hardware: HardwareProbeReport = createEmptyHardwareReport();
  private runtimeLogs: RuntimeLogEntry[] = [];

  private earsVariant: EarsModelVariant = 'bge_base';
  private eyesVariant: EyesModelVariant = 'clip_b16';
  private localLlmModel: LocalLlmModelId = 'none';

  // Deduplication promises so double-clicking Download/Load never starts concurrent loads
  private earsLoadPromise: Promise<boolean> | null = null;
  private eyesLoadPromise: Promise<boolean> | null = null;
  private llmLoadPromise: Promise<boolean> | null = null;

  private earsState: OnnxSenseState = {
    id: 'ears',
    label: 'Semantic Ears (BGE-Base 109M)',
    modelId: EARS_BGE_MODEL_ID,
    approxSizeMb: 109,
    status: 'not_downloaded',
    progress: 0,
    loadedBytes: 0,
    totalBytes: 0,
    cachedSizeMb: 0,
    cachedDtypes: [],
    isPartialCache: false,
    device: 'fallback',
    dtype: 'q8',
    loadTimeMs: 0,
    lastLatencyMs: 0,
    lastTokensPerSec: null,
    error: null,
    activeFile: '',
  };

  private eyesState: OnnxSenseState = {
    id: 'eyes',
    label: 'Visual Eyes (CLIP-B/16 150M)',
    modelId: EYES_CLIP_B16_MODEL_ID,
    approxSizeMb: 150,
    status: 'not_downloaded',
    progress: 0,
    loadedBytes: 0,
    totalBytes: 0,
    cachedSizeMb: 0,
    cachedDtypes: [],
    isPartialCache: false,
    device: 'fallback',
    dtype: 'q8',
    loadTimeMs: 0,
    lastLatencyMs: 0,
    lastTokensPerSec: null,
    error: null,
    activeFile: '',
  };

  private llmState: OnnxSenseState = {
    id: 'llm',
    label: 'Built-In Fast Neural Voice (Lightest · Instant)',
    modelId: 'local-neural-9.2m',
    approxSizeMb: 0,
    status: 'not_downloaded',
    progress: 0,
    loadedBytes: 0,
    totalBytes: 0,
    cachedSizeMb: 0,
    cachedDtypes: [],
    isPartialCache: false,
    device: 'fallback',
    dtype: 'fp32',
    loadTimeMs: 0,
    lastLatencyMs: 0,
    lastTokensPerSec: null,
    error: null,
    activeFile: '',
  };

  constructor() {
    this.restorePrefs();
    if (typeof window !== 'undefined') {
      void this.requestStoragePersistenceOnce();
      void this.probeHardwareMainThreadQuietly();
      void this.refreshCacheInspection();
    }
  }

  private async requestStoragePersistenceOnce(): Promise<void> {
    if (typeof navigator === 'undefined' || !navigator.storage?.persist) return;
    try {
      const persisted = await navigator.storage.persist();
      this.storagePersisted = Boolean(persisted);
      this.pushLog(
        persisted ? 'ok' : 'info',
        'CACHE',
        persisted
          ? 'Persistent mobile storage granted (models protected from auto-eviction).'
          : 'Browser storage persistence best-effort requested.',
      );
      this.emit();
    } catch {
      this.storagePersisted = null;
    }
  }

  private pushLog(
    level: RuntimeLogEntry['level'],
    category: RuntimeLogEntry['category'],
    message: string,
    ts = Date.now(),
  ): void {
    this.runtimeLogs.push({
      id: this.nextLogId++,
      ts,
      level,
      category,
      message,
    });
    if (this.runtimeLogs.length > MAX_RUNTIME_LOGS) {
      this.runtimeLogs.splice(0, this.runtimeLogs.length - MAX_RUNTIME_LOGS);
    }
  }

  private restorePrefs(): void {
    if (typeof window === 'undefined') return;
    try {
      const raw = window.localStorage.getItem(PREF_KEY);
      if (!raw) return;
      const p = JSON.parse(raw) as Partial<{
        computeBackend: ComputeBackendPref;
        autoLoadCachedSenses: boolean;
        earsVariant: EarsModelVariant;
        eyesVariant: EyesModelVariant;
        localLlmModel: LocalLlmModelId;
      }>;
      if (
        p.computeBackend === 'auto' ||
        p.computeBackend === 'experimental_webnn' ||
        p.computeBackend === 'webgpu' ||
        p.computeBackend === 'webnn_npu' ||
        p.computeBackend === 'webnn_gpu' ||
        p.computeBackend === 'wasm'
      ) {
        this.computeBackend = p.computeBackend;
      }
      if (typeof p.autoLoadCachedSenses === 'boolean') {
        this.autoLoadCachedSenses = p.autoLoadCachedSenses;
      }
      if (p.earsVariant === 'minilm' || p.earsVariant === 'bge_base' || p.earsVariant === 'bge_large') {
        this.earsVariant = p.earsVariant;
        this.applyEarsMetadata();
      }
      if (p.eyesVariant === 'clip_b32' || p.eyesVariant === 'clip_b16' || p.eyesVariant === 'clip_l14') {
        this.eyesVariant = p.eyesVariant;
        this.applyEyesMetadata();
      }
      if (
        p.localLlmModel === 'none' ||
        p.localLlmModel === 'smollm2' ||
        p.localLlmModel === 'qwen25' ||
        p.localLlmModel === 'qwen3' ||
        p.localLlmModel === 'gemma3'
      ) {
        this.localLlmModel = p.localLlmModel;
        this.applyLlmMetadata();
      }
    } catch {
      /* ignore corrupt prefs */
    }
  }

  private loadPrefs(): {
    earsCached?: boolean;
    eyesCached?: boolean;
    autoLoadCachedSenses?: boolean;
  } {
    if (typeof window === 'undefined') return {};
    try {
      const raw = window.localStorage.getItem(PREF_KEY);
      return raw
        ? (JSON.parse(raw) as {
            earsCached?: boolean;
            eyesCached?: boolean;
            autoLoadCachedSenses?: boolean;
          })
        : {};
    } catch {
      return {};
    }
  }

  private savePrefs(patch: Record<string, unknown>): void {
    if (typeof window === 'undefined') return;
    try {
      const prev = this.loadPrefs();
      window.localStorage.setItem(
        PREF_KEY,
        JSON.stringify({
          ...prev,
          computeBackend: this.computeBackend,
          autoLoadCachedSenses: this.autoLoadCachedSenses,
          earsVariant: this.earsVariant,
          eyesVariant: this.eyesVariant,
          localLlmModel: this.localLlmModel,
          ...patch,
        }),
      );
    } catch {
      /* ignore quota */
    }
  }

  private reconcileSingleSense(
    state: OnnxSenseState,
    options: { clearError?: boolean; skipCacheStatus?: boolean } = {},
  ): OnnxSenseState {
    if (options.skipCacheStatus) {
      return {
        ...state,
        cachedSizeMb: 0,
        cachedDtypes: [],
        isPartialCache: false,
      };
    }

    const entry = this.cacheReport.models.find((m) => m.modelId === state.modelId);
    const cachedSizeMb = entry ? entry.sizeMb : 0;
    const cachedDtypes = entry ? [...entry.dtypes] : [];
    const isPartialCache = Boolean(entry && entry.status === 'partial');

    const isActiveOrBusy =
      state.status === 'ready' ||
      state.status === 'downloading' ||
      state.status === 'loading_cache';

    let nextStatus = state.status;
    let nextError = state.error;

    if (!isActiveOrBusy) {
      if (state.status === 'error' && !options.clearError) {
        nextStatus = 'error';
      } else {
        nextStatus = entry?.status === 'cached' ? 'cached_on_disk' : 'not_downloaded';
        if (options.clearError) nextError = null;
      }
    }

    return {
      ...state,
      status: nextStatus,
      cachedSizeMb,
      cachedDtypes,
      isPartialCache,
      error: nextError,
    };
  }

  private reconcileStatesFromCacheReport(clearErrors = false): void {
    this.earsState = this.reconcileSingleSense(this.earsState, { clearError: clearErrors });
    this.eyesState = this.reconcileSingleSense(this.eyesState, { clearError: clearErrors });
    this.llmState = this.reconcileSingleSense(this.llmState, {
      clearError: clearErrors,
      skipCacheStatus: this.localLlmModel === 'none',
    });
  }

  /**
   * Read-only inspection of `transformers-cache` (ZERO network calls!).
   * Runs automatically on startup and whenever `Settings -> Mind` opens.
   */
  public async refreshCacheInspection(clearErrors = false): Promise<TransformersCacheReport> {
    const report = await inspectTransformersCache();
    this.cacheReport = report;
    this.reconcileStatesFromCacheReport(clearErrors);
    this.emit();
    return report;
  }

  public setAutoLoadCachedSenses(enabled: boolean): void {
    if (this.autoLoadCachedSenses === enabled) return;
    this.autoLoadCachedSenses = enabled;
    this.savePrefs({ autoLoadCachedSenses: enabled });
    this.pushLog(
      'info',
      'CACHE',
      `Auto-load cached Ears & Eyes on startup set to ${enabled ? 'On' : 'Off'}.`,
    );
    this.emit();
  }

  private async probeHardwareMainThreadQuietly(): Promise<void> {
    if (typeof window === 'undefined') return;
    const ua = navigator.userAgent ?? '';
    const isAndroid = /android/i.test(ua);

    const webgpu: WebGpuProbeInfo = {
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
    const nav = navigator as Navigator & {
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
      ml?: {
        createContext?: (opts: { deviceType: 'npu' | 'gpu' | 'cpu' }) => Promise<{
          destroy?: () => void;
        } | null>;
      };
    };

    try {
      if ('gpu' in nav && typeof nav.gpu?.requestAdapter === 'function') {
        const adapter = await nav.gpu.requestAdapter();
        if (adapter) {
          const info = adapter.info ?? {};
          webgpu.available = true;
          webgpu.vendor = typeof info.vendor === 'string' ? info.vendor.trim() : '';
          webgpu.architecture = typeof info.architecture === 'string' ? info.architecture.trim() : '';
          webgpu.device = typeof info.device === 'string' ? info.device.trim() : '';
          webgpu.description = typeof info.description === 'string' ? info.description.trim() : '';
          webgpu.adapterName =
            [webgpu.vendor, webgpu.architecture, webgpu.device, webgpu.description]
              .filter(Boolean)
              .filter((s, i, a) => a.indexOf(s) === i)
              .join(' · ') || 'WebGPU Adapter';
          webgpu.isFallbackAdapter = Boolean(
            (adapter as unknown as { isFallbackAdapter?: boolean }).isFallbackAdapter,
          );
          webgpu.shaderF16 = Boolean(adapter.features?.has?.('shader-f16'));
        } else {
          webgpu.error = 'requestAdapter() returned null';
        }
      } else {
        webgpu.error = 'navigator.gpu unavailable';
      }
    } catch (err) {
      webgpu.error = err instanceof Error ? err.message : String(err);
    }

    const webnn: WebNnProbeInfo = {
      supported: false,
      npu: { available: false, error: 'navigator.ml unavailable' },
      gpu: { available: false, error: 'navigator.ml unavailable' },
      cpu: { available: false, error: 'navigator.ml unavailable' },
      androidLiteRtNote: isAndroid,
    };

    if ('ml' in nav && typeof nav.ml?.createContext === 'function') {
      webnn.supported = true;
      const testNn = async (deviceType: 'npu' | 'gpu' | 'cpu'): Promise<WebNnDeviceProbe> => {
        try {
          const ctx = await nav.ml!.createContext!({ deviceType });
          if (!ctx) return { available: false, error: `createContext(${deviceType}) returned null` };
          if (typeof ctx.destroy === 'function') {
            try {
              ctx.destroy();
            } catch {
              /* ignore */
            }
          }
          return { available: true, error: null };
        } catch (err) {
          return { available: false, error: err instanceof Error ? err.message : String(err) };
        }
      };
      const [npu, gpu, cpu] = await Promise.all([
        testNn('npu'),
        testNn('gpu'),
        testNn('cpu'),
      ]);
      webnn.npu = npu;
      webnn.gpu = gpu;
      webnn.cpu = cpu;
    }

    this.hardware = {
      probedAt: Date.now(),
      webgpu,
      webnn,
      userAgent: ua,
    };

    this.pushLog(
      webgpu.available ? 'ok' : 'warn',
      'HW',
      webgpu.available
        ? `Startup WebGPU: ${webgpu.adapterName} (f16=${webgpu.shaderF16 ? 'yes' : 'no'}${webgpu.isFallbackAdapter ? ', software fallback' : ''})`
        : `Startup WebGPU unavailable (${webgpu.error ?? 'none'})`,
    );
    this.pushLog(
      'info',
      'HW',
      webnn.supported
        ? `Startup WebNN: npu ${webnn.npu.available ? '✓' : '✗'} · gpu ${webnn.gpu.available ? '✓' : '✗'} · cpu ${webnn.cpu.available ? '✓' : '✗'}`
        : `Startup WebNN unavailable (${webnn.npu.error ?? 'not exposed'})`,
    );
    this.emit();
  }

  public async reprobeHardware(): Promise<HardwareProbeReport> {
    this.pushLog('info', 'HW', 'Re-probing WebGPU & WebNN hardware capabilities...');
    this.emit();
    const w = this.ensureWorker();
    if (w) {
      try {
        const res = await this.rpc({ type: 'probe_hardware' });
        if (res.hardware && typeof res.hardware === 'object') {
          this.hardware = res.hardware as HardwareProbeReport;
          this.emit();
          return this.hardware;
        }
      } catch (err) {
        this.pushLog(
          'warn',
          'HW',
          `Worker probe failed (${err instanceof Error ? err.message : String(err)}), running main-thread probe`,
        );
      }
    }
    await this.probeHardwareMainThreadQuietly();
    return this.hardware;
  }

  public clearRuntimeLogs(): void {
    this.runtimeLogs = [];
    this.pushLog('info', 'HW', 'Runtime log cleared.');
    this.emit();
  }

  public formatRuntimeLogsForCopy(): string {
    const hw = this.hardware;
    const header = [
      `=== Mi Hardware & Runtime Log ===`,
      `Compute Backend Pref: ${this.computeBackend}`,
      `Auto-load Cached Senses: ${this.autoLoadCachedSenses ? 'On' : 'Off'}`,
      `Transformers Cache: ${this.cacheReport.totalCacheMb} MB (${this.cacheReport.models.length} models)`,
      `WebGPU: ${hw.webgpu.available ? `Ready (${hw.webgpu.adapterName}, f16=${hw.webgpu.shaderF16 ? 'yes' : 'no'})` : `Unavailable (${hw.webgpu.error ?? 'none'})`}`,
      `WebNN: ${hw.webnn.supported ? `npu=${hw.webnn.npu.available ? 'yes' : 'no'} gpu=${hw.webnn.gpu.available ? 'yes' : 'no'} cpu=${hw.webnn.cpu.available ? 'yes' : 'no'}` : 'Unavailable'}`,
      `Models:`,
      `  - Ears (${this.earsState.modelId}): ${this.earsState.status} | ${formatBackendLabel(this.earsState.device)} | ${this.earsState.dtype} | ${this.earsState.lastLatencyMs}ms`,
      `  - Eyes (${this.eyesState.modelId}): ${this.eyesState.status} | ${formatBackendLabel(this.eyesState.device)} | ${this.eyesState.dtype} | ${this.eyesState.lastLatencyMs}ms`,
      `  - Voice LLM (${this.llmState.modelId}): ${this.llmState.status} | ${formatBackendLabel(this.llmState.device)} | ${this.llmState.dtype} | ${this.llmState.lastTokensPerSec ? `${this.llmState.lastTokensPerSec} tok/s` : `${this.llmState.lastLatencyMs}ms`}`,
      `--- Event Log (${this.runtimeLogs.length}) ---`,
    ];
    return [...header, ...this.runtimeLogs.map(formatRuntimeLogLine)].join('\n');
  }

  private applyEarsMetadata(): void {
    const opt = EARS_MODEL_OPTIONS.find((o) => o.id === this.earsVariant) ?? EARS_MODEL_OPTIONS[1];
    this.earsState = {
      ...this.earsState,
      label: `Semantic Ears (${opt.shortLabel})`,
      modelId: opt.modelId,
      approxSizeMb: opt.approxSizeMb,
    };
  }

  private applyEyesMetadata(): void {
    const opt = EYES_MODEL_OPTIONS.find((o) => o.id === this.eyesVariant) ?? EYES_MODEL_OPTIONS[1];
    this.eyesState = {
      ...this.eyesState,
      label: `Visual Eyes (${opt.shortLabel})`,
      modelId: opt.modelId,
      approxSizeMb: opt.approxSizeMb,
    };
  }

  private applyLlmMetadata(): void {
    const opt = LOCAL_LLM_OPTIONS.find((o) => o.id === this.localLlmModel) ?? LOCAL_LLM_OPTIONS[0];
    this.llmState = {
      ...this.llmState,
      label: opt.label,
      modelId: opt.modelId,
      approxSizeMb: opt.approxSizeMb,
      dtype: opt.dtype,
    };
  }

  public subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  public onEarsReady(fn: () => void): () => void {
    this.onEarsReadyHooks.add(fn);
    return () => {
      this.onEarsReadyHooks.delete(fn);
    };
  }

  public onEarsChanged(fn: () => void): () => void {
    this.onEarsChangedHooks.add(fn);
    return () => {
      this.onEarsChangedHooks.delete(fn);
    };
  }

  private computeEstimatedRamMb(): number {
    let total = 37;
    if (this.earsState.status === 'ready') total += this.earsState.approxSizeMb;
    if (this.eyesState.status === 'ready') total += this.eyesState.approxSizeMb;
    if (this.llmState.status === 'ready') total += this.llmState.approxSizeMb;
    return total;
  }

  private resolveActiveBackend(): OnnxRuntimeBackend {
    for (const s of [this.earsState, this.eyesState, this.llmState]) {
      if (s.status === 'ready' && s.device !== 'fallback') {
        return s.device;
      }
    }
    const chain = buildBackendFallbackChain(this.computeBackend, this.hardware);
    return chain[0] ?? 'wasm';
  }

  private emit(): void {
    this.snapshotCache = {
      ears: { ...this.earsState, cachedDtypes: [...this.earsState.cachedDtypes] },
      eyes: { ...this.eyesState, cachedDtypes: [...this.eyesState.cachedDtypes] },
      llm: { ...this.llmState, cachedDtypes: [...this.llmState.cachedDtypes] },
      computeBackend: this.computeBackend,
      autoLoadCachedSenses: this.autoLoadCachedSenses,
      storagePersisted: this.storagePersisted,
      cacheReport: {
        ...this.cacheReport,
        models: this.cacheReport.models.map((m) => ({
          ...m,
          files: [...m.files],
          dtypes: [...m.dtypes],
        })),
        partialModelIds: [...this.cacheReport.partialModelIds],
        orphanedUrls: [...this.cacheReport.orphanedUrls],
        storageEstimate: { ...this.cacheReport.storageEstimate },
      },
      webgpuAvailable: this.hardware.webgpu.available,
      gpuAdapterName: this.hardware.webgpu.adapterName,
      hardware: {
        ...this.hardware,
        webgpu: { ...this.hardware.webgpu },
        webnn: {
          ...this.hardware.webnn,
          npu: { ...this.hardware.webnn.npu },
          gpu: { ...this.hardware.webnn.gpu },
          cpu: { ...this.hardware.webnn.cpu },
        },
      },
      runtimeLogs: [...this.runtimeLogs],
      activeBackend: this.resolveActiveBackend(),
      estimatedLoadedRamMb: this.computeEstimatedRamMb(),
      earsVariant: this.earsVariant,
      eyesVariant: this.eyesVariant,
      localLlmModel: this.localLlmModel,
      workerMode: this.workerFailed ? 'fallback' : 'worker',
    };
    this.listeners.forEach((fn) => fn());
  }

  public getSnapshot(): OnnxSensesSnapshot {
    if (!this.snapshotCache) this.emit();
    return this.snapshotCache!;
  }

  public isEarsReady(): boolean {
    return this.earsState.status === 'ready';
  }

  public isEyesReady(): boolean {
    return this.eyesState.status === 'ready';
  }

  public isLlmReady(): boolean {
    return this.localLlmModel !== 'none' && this.llmState.status === 'ready';
  }

  public getActiveEyesEncoderId(): string {
    return this.eyesState.status === 'ready' ? this.eyesVariant : 'fallback';
  }

  public getActiveEarsEncoderId(): string {
    return this.earsState.status === 'ready' ? this.earsVariant : 'fallback';
  }

  public setComputeBackend(pref: ComputeBackendPref): void {
    if (this.computeBackend === pref) return;
    this.computeBackend = pref;
    this.savePrefs({ computeBackend: pref });
    this.pushLog(
      'info',
      'HW',
      `Compute Backend switched to "${pref}" (planned chain: ${buildBackendFallbackChain(pref, this.hardware).join(' → ') || 'none'})`,
    );

    const wasEarsReady = this.earsState.status === 'ready';
    const wasEyesReady = this.eyesState.status === 'ready';
    const wasLlmReady = this.llmState.status === 'ready';
    if (this.worker) {
      if (wasEarsReady) void this.rpc({ type: 'dispose_ears' }).catch(() => {});
      if (wasEyesReady) void this.rpc({ type: 'dispose_eyes' }).catch(() => {});
      if (wasLlmReady) void this.rpc({ type: 'unload_llm' }).catch(() => {});
    }
    if (wasEarsReady) {
      this.earsState = {
        ...this.earsState,
        status: 'not_downloaded',
        progress: 0,
        loadedBytes: 0,
        totalBytes: 0,
        device: 'fallback',
        error: null,
      };
    }
    if (wasEyesReady) {
      this.eyesState = {
        ...this.eyesState,
        status: 'not_downloaded',
        progress: 0,
        loadedBytes: 0,
        totalBytes: 0,
        device: 'fallback',
        error: null,
      };
    }
    if (wasLlmReady) {
      this.llmState = {
        ...this.llmState,
        status: 'not_downloaded',
        progress: 0,
        loadedBytes: 0,
        totalBytes: 0,
        device: 'fallback',
        error: null,
      };
    }
    this.reconcileStatesFromCacheReport(true);
    this.emit();
  }

  public setEarsVariant(variant: EarsModelVariant): void {
    if (this.earsVariant === variant) return;
    this.earsVariant = variant;
    const wasReady = this.earsState.status === 'ready';
    if (this.worker) {
      void this.rpc({ type: 'dispose_ears' }).catch(() => {});
    }
    this.earsState = {
      ...this.earsState,
      status: 'not_downloaded',
      progress: 0,
      loadedBytes: 0,
      totalBytes: 0,
      device: 'fallback',
      error: null,
      activeFile: '',
    };
    this.applyEarsMetadata();
    this.reconcileStatesFromCacheReport(true);
    this.savePrefs({ earsVariant: variant });
    this.emit();
    this.onEarsChangedHooks.forEach((fn) => fn());
    // Only auto-load when switching tiers if the newly selected model is ALREADY cached on disk
    if (wasReady && this.earsState.status === 'cached_on_disk') {
      void this.loadEars();
    }
  }

  public setEyesVariant(variant: EyesModelVariant): void {
    if (this.eyesVariant === variant) return;
    this.eyesVariant = variant;
    const wasReady = this.eyesState.status === 'ready';
    if (this.worker) {
      void this.rpc({ type: 'dispose_eyes' }).catch(() => {});
    }
    this.eyesState = {
      ...this.eyesState,
      status: 'not_downloaded',
      progress: 0,
      loadedBytes: 0,
      totalBytes: 0,
      device: 'fallback',
      error: null,
      activeFile: '',
    };
    this.applyEyesMetadata();
    this.reconcileStatesFromCacheReport(true);
    this.savePrefs({ eyesVariant: variant });
    this.emit();
    // Only auto-load when switching tiers if the newly selected model is ALREADY cached on disk
    if (wasReady && this.eyesState.status === 'cached_on_disk') {
      void this.loadEyes();
    }
  }

  public setLocalLlmModel(model: LocalLlmModelId): void {
    if (this.localLlmModel === model) return;
    this.localLlmModel = model;
    if (this.worker) {
      void this.rpc({ type: 'unload_llm' }).catch(() => {});
    }
    this.llmState = {
      ...this.llmState,
      status: 'not_downloaded',
      progress: 0,
      loadedBytes: 0,
      totalBytes: 0,
      device: 'fallback',
      error: null,
      activeFile: '',
      lastTokensPerSec: null,
    };
    this.applyLlmMetadata();
    this.reconcileStatesFromCacheReport(true);
    this.savePrefs({ localLlmModel: model });
    this.emit();
  }

  private ensureWorker(): Worker | null {
    if (typeof window === 'undefined' || typeof Worker === 'undefined') return null;
    if (this.workerFailed) return null;
    if (this.worker) return this.worker;
    try {
      const w = new Worker(new URL('./onnxSensesWorker.ts', import.meta.url), {
        type: 'module',
      });
      w.onmessage = (event: MessageEvent<Record<string, unknown>>) => {
        const msg = event.data;
        if (!msg) return;
        if (msg.type === 'runtime_log') {
          this.pushLog(
            (msg.level as RuntimeLogEntry['level']) ?? 'info',
            (msg.category as RuntimeLogEntry['category']) ?? 'HW',
            String(msg.message ?? ''),
            Number(msg.ts) || Date.now(),
          );
          this.emit();
          return;
        }
        if (msg.type === 'progress') {
          const sense = msg.sense as 'ears' | 'eyes' | 'llm';
          const phase = msg.phase === 'loading_cache' ? 'loading_cache' : 'downloading';
          const progress = Number(msg.progress) || 0;
          const loadedBytes = Number(msg.loadedBytes) || 0;
          const totalBytes = Number(msg.totalBytes) || 0;
          const file = String(msg.file ?? '');
          const statusText = String(msg.statusText ?? '');
          const activeLabel =
            phase === 'loading_cache'
              ? statusText || 'Loading from local cache...'
              : file || statusText;

          if (sense === 'ears') {
            this.earsState = {
              ...this.earsState,
              status: phase,
              progress,
              loadedBytes,
              totalBytes,
              activeFile: activeLabel,
            };
          } else if (sense === 'eyes') {
            this.eyesState = {
              ...this.eyesState,
              status: phase,
              progress,
              loadedBytes,
              totalBytes,
              activeFile: activeLabel,
            };
          } else if (sense === 'llm') {
            this.llmState = {
              ...this.llmState,
              status: phase,
              progress,
              loadedBytes,
              totalBytes,
              activeFile: activeLabel,
            };
          }
          this.emit();
          return;
        }
        const id = Number(msg.id);
        const entry = this.pending.get(id);
        if (!entry) return;
        this.pending.delete(id);
        if (msg.ok) {
          entry.resolve(msg);
        } else {
          const err = new Error(String(msg.error ?? 'ONNX worker error')) as Error & {
            aborted?: boolean;
          };
          if (msg.aborted) {
            err.name = 'AbortError';
            err.aborted = true;
          }
          entry.reject(err);
        }
      };
      w.onerror = () => {
        this.workerFailed = true;
        this.worker = null;
        this.pushLog('error', 'HW', 'ONNX Web Worker crashed; using local TS fallback.');
        this.pending.forEach((p) => p.reject(new Error('ONNX worker crashed')));
        this.pending.clear();
        this.emit();
      };
      this.worker = w;
      void this.rpc({ type: 'probe_hardware' })
        .then((res) => {
          if (res.hardware && typeof res.hardware === 'object') {
            this.hardware = res.hardware as HardwareProbeReport;
          }
          this.emit();
        })
        .catch(() => {});
      this.emit();
      return w;
    } catch {
      this.workerFailed = true;
      return null;
    }
  }

  private rpc(
    payload: Record<string, unknown>,
    transfer?: Transferable[],
  ): Promise<Record<string, unknown>> {
    const worker = this.ensureWorker();
    if (!worker) {
      return Promise.reject(new Error('Web Worker unavailable'));
    }
    const id = this.nextRpcId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      if (transfer && transfer.length > 0) {
        worker.postMessage({ ...payload, id }, transfer);
      } else {
        worker.postMessage({ ...payload, id });
      }
    });
  }

  private isCancelledError(err: unknown): boolean {
    if (!err) return false;
    const e = err as { name?: string; aborted?: boolean; message?: string };
    const msg = String(e.message ?? '').toLowerCase();
    return Boolean(e.aborted || e.name === 'AbortError' || msg.includes('cancelled') || msg.includes('aborted'));
  }

  public cancelActiveLoad(sense: 'ears' | 'eyes' | 'llm'): void {
    if (!this.worker) return;
    this.worker.postMessage({ type: 'cancel_load', sense });
  }

  /**
   * Startup auto-loader: inspects real `transformers-cache` (zero network calls)
   * and loads already-cached Ears & Eyes sequentially if `autoLoadCachedSenses` is On.
   */
  public warmUpCachedInBackground(): void {
    if (typeof window === 'undefined') return;
    window.setTimeout(() => {
      void (async () => {
        await this.refreshCacheInspection();
        if (!this.autoLoadCachedSenses) return;
        if (this.earsState.status === 'cached_on_disk') {
          await this.loadEars();
        }
        if (this.eyesState.status === 'cached_on_disk') {
          await this.loadEyes();
        }
      })();
    }, 1500);
  }

  public async loadEars(): Promise<boolean> {
    if (this.earsState.status === 'ready') return true;
    if (this.earsLoadPromise) return this.earsLoadPromise;

    const run = async (): Promise<boolean> => {
      const fromDisk = this.earsState.status === 'cached_on_disk';
      this.earsState = {
        ...this.earsState,
        status: fromDisk ? 'loading_cache' : 'downloading',
        progress: fromDisk ? 15 : 4,
        loadedBytes: 0,
        totalBytes: 0,
        error: null,
        activeFile: fromDisk ? 'Loading from local cache...' : 'Connecting to Hugging Face...',
      };
      this.emit();

      try {
        const res = await this.rpc({
          type: 'load_ears',
          earsVariant: this.earsVariant,
          computeBackend: this.computeBackend,
        });
        this.earsState = {
          ...this.earsState,
          status: 'ready',
          progress: 100,
          loadedBytes: 0,
          totalBytes: 0,
          device: (res.device as OnnxBackendDevice) ?? 'wasm',
          dtype: String(res.dtype ?? 'q8'),
          loadTimeMs: Number(res.loadTimeMs) || Number(res.latencyMs) || 0,
          lastLatencyMs: Number(res.latencyMs) || 0,
          error: null,
          activeFile: '',
        };
        this.savePrefs({ earsCached: true });
        this.emit();
        void this.refreshCacheInspection();
        this.onEarsReadyHooks.forEach((fn) => fn());
        return true;
      } catch (err) {
        const cancelled = this.isCancelledError(err);
        this.earsState = {
          ...this.earsState,
          status: cancelled ? 'not_downloaded' : 'error',
          progress: 0,
          loadedBytes: 0,
          totalBytes: 0,
          device: 'fallback',
          error: cancelled
            ? null
            : err instanceof Error
              ? err.message
              : 'Download unavailable offline',
          activeFile: '',
        };
        await this.refreshCacheInspection(cancelled);
        return false;
      } finally {
        this.earsLoadPromise = null;
      }
    };

    this.earsLoadPromise = run();
    return this.earsLoadPromise;
  }

  public async loadEyes(): Promise<boolean> {
    if (this.eyesState.status === 'ready') return true;
    if (this.eyesLoadPromise) return this.eyesLoadPromise;

    const run = async (): Promise<boolean> => {
      const fromDisk = this.eyesState.status === 'cached_on_disk';
      this.eyesState = {
        ...this.eyesState,
        status: fromDisk ? 'loading_cache' : 'downloading',
        progress: fromDisk ? 15 : 4,
        loadedBytes: 0,
        totalBytes: 0,
        error: null,
        activeFile: fromDisk ? 'Loading from local cache...' : 'Connecting to Hugging Face...',
      };
      this.emit();

      try {
        const res = await this.rpc({
          type: 'load_eyes',
          eyesVariant: this.eyesVariant,
          computeBackend: this.computeBackend,
        });
        this.eyesState = {
          ...this.eyesState,
          status: 'ready',
          progress: 100,
          loadedBytes: 0,
          totalBytes: 0,
          device: (res.device as OnnxBackendDevice) ?? 'wasm',
          dtype: String(res.dtype ?? 'q8'),
          loadTimeMs: Number(res.loadTimeMs) || Number(res.latencyMs) || 0,
          lastLatencyMs: Number(res.latencyMs) || 0,
          error: null,
          activeFile: '',
        };
        this.savePrefs({ eyesCached: true });
        this.emit();
        void this.refreshCacheInspection();
        return true;
      } catch (err) {
        const cancelled = this.isCancelledError(err);
        this.eyesState = {
          ...this.eyesState,
          status: cancelled ? 'not_downloaded' : 'error',
          progress: 0,
          loadedBytes: 0,
          totalBytes: 0,
          device: 'fallback',
          error: cancelled
            ? null
            : err instanceof Error
              ? err.message
              : 'Download unavailable offline',
          activeFile: '',
        };
        await this.refreshCacheInspection(cancelled);
        return false;
      } finally {
        this.eyesLoadPromise = null;
      }
    };

    this.eyesLoadPromise = run();
    return this.eyesLoadPromise;
  }

  public async loadLocalLlm(model?: LocalLlmModelId): Promise<boolean> {
    const target = model ?? this.localLlmModel;
    if (target === 'none') {
      this.setLocalLlmModel('none');
      return false;
    }
    if (target !== this.localLlmModel) {
      this.setLocalLlmModel(target);
    }
    if (this.llmState.status === 'ready') return true;
    if (this.llmLoadPromise) return this.llmLoadPromise;

    const run = async (): Promise<boolean> => {
      const fromDisk = this.llmState.status === 'cached_on_disk';
      this.llmState = {
        ...this.llmState,
        status: fromDisk ? 'loading_cache' : 'downloading',
        progress: fromDisk ? 15 : 4,
        loadedBytes: 0,
        totalBytes: 0,
        error: null,
        activeFile: fromDisk ? 'Loading from local cache...' : 'Connecting to Hugging Face...',
      };
      this.emit();

      try {
        const res = await this.rpc({
          type: 'load_llm',
          llmModel: target,
          computeBackend: this.computeBackend,
        });
        this.llmState = {
          ...this.llmState,
          status: 'ready',
          progress: 100,
          loadedBytes: 0,
          totalBytes: 0,
          device: (res.device as OnnxBackendDevice) ?? 'wasm',
          dtype: String(res.dtype ?? this.llmState.dtype),
          loadTimeMs: Number(res.loadTimeMs) || Number(res.latencyMs) || 0,
          lastLatencyMs: Number(res.latencyMs) || 0,
          error: null,
          activeFile: '',
        };
        this.emit();
        void this.refreshCacheInspection();
        return true;
      } catch (err) {
        const cancelled = this.isCancelledError(err);
        this.llmState = {
          ...this.llmState,
          status: cancelled ? 'not_downloaded' : 'error',
          progress: 0,
          loadedBytes: 0,
          totalBytes: 0,
          device: 'fallback',
          error: cancelled
            ? null
            : err instanceof Error
              ? err.message
              : 'Offline voice download failed',
          activeFile: '',
        };
        await this.refreshCacheInspection(cancelled);
        return false;
      } finally {
        this.llmLoadPromise = null;
      }
    };

    this.llmLoadPromise = run();
    return this.llmLoadPromise;
  }

  public async unloadEars(): Promise<void> {
    if (this.worker) {
      try {
        await this.rpc({ type: 'dispose_ears' });
      } catch {
        /* ignore */
      }
    }
    this.earsState = {
      ...this.earsState,
      status: 'not_downloaded',
      progress: 0,
      loadedBytes: 0,
      totalBytes: 0,
      device: 'fallback',
      loadTimeMs: 0,
      lastLatencyMs: 0,
      error: null,
      activeFile: '',
    };
    await this.refreshCacheInspection(true);
  }

  public async unloadEyes(): Promise<void> {
    if (this.worker) {
      try {
        await this.rpc({ type: 'dispose_eyes' });
      } catch {
        /* ignore */
      }
    }
    this.eyesState = {
      ...this.eyesState,
      status: 'not_downloaded',
      progress: 0,
      loadedBytes: 0,
      totalBytes: 0,
      device: 'fallback',
      loadTimeMs: 0,
      lastLatencyMs: 0,
      error: null,
      activeFile: '',
    };
    await this.refreshCacheInspection(true);
  }

  public async unloadLocalLlm(): Promise<void> {
    if (this.worker) {
      try {
        await this.rpc({ type: 'unload_llm' });
      } catch {
        /* ignore */
      }
    }
    this.llmState = {
      ...this.llmState,
      status: 'not_downloaded',
      progress: 0,
      loadedBytes: 0,
      totalBytes: 0,
      device: 'fallback',
      loadTimeMs: 0,
      lastLatencyMs: 0,
      lastTokensPerSec: null,
      error: null,
      activeFile: '',
    };
    await this.refreshCacheInspection(true);
  }

  public async downloadAndCacheAll(): Promise<{ ears: boolean; eyes: boolean }> {
    const ears = await this.loadEars();
    const eyes = await this.loadEyes();
    return { ears, eyes };
  }

  /**
   * Disposes (if active in memory) and deletes ONLY the specified `modelId` from `transformers-cache`.
   */
  public async deleteCachedModel(modelId: string): Promise<{ deletedCount: number; freedBytes: number }> {
    let result = { deletedCount: 0, freedBytes: 0 };
    if (this.worker) {
      try {
        const res = await this.rpc({ type: 'delete_model_cache', modelId });
        if (res.deleted && typeof res.deleted === 'object') {
          result = res.deleted as { deletedCount: number; freedBytes: number };
        }
        if (res.cacheReport && typeof res.cacheReport === 'object') {
          this.cacheReport = res.cacheReport as TransformersCacheReport;
        }
      } catch {
        result = await deleteModelFromTransformersCache(modelId);
      }
    } else {
      result = await deleteModelFromTransformersCache(modelId);
      this.pushLog(
        'info',
        'CACHE',
        `Deleted "${modelId}" (${result.deletedCount} files, ${(result.freedBytes / (1024 * 1024)).toFixed(1)} MB freed).`,
      );
    }

    if (this.earsState.modelId === modelId) {
      this.earsState = {
        ...this.earsState,
        status: 'not_downloaded',
        progress: 0,
        loadedBytes: 0,
        totalBytes: 0,
        device: 'fallback',
        loadTimeMs: 0,
        lastLatencyMs: 0,
        error: null,
        activeFile: '',
      };
    }
    if (this.eyesState.modelId === modelId) {
      this.eyesState = {
        ...this.eyesState,
        status: 'not_downloaded',
        progress: 0,
        loadedBytes: 0,
        totalBytes: 0,
        device: 'fallback',
        loadTimeMs: 0,
        lastLatencyMs: 0,
        error: null,
        activeFile: '',
      };
    }
    if (this.llmState.modelId === modelId) {
      this.llmState = {
        ...this.llmState,
        status: 'not_downloaded',
        progress: 0,
        loadedBytes: 0,
        totalBytes: 0,
        device: 'fallback',
        loadTimeMs: 0,
        lastLatencyMs: 0,
        lastTokensPerSec: null,
        error: null,
        activeFile: '',
      };
    }

    await this.refreshCacheInspection(true);
    return result;
  }

  /**
   * Removes ONLY partial/interrupted model downloads and orphaned files from `transformers-cache`.
   */
  public async cleanPartialCachedFiles(): Promise<{ deletedCount: number; removedModels: string[] }> {
    let result = { deletedCount: 0, removedModels: [] as string[] };
    if (this.worker) {
      try {
        const res = await this.rpc({ type: 'clean_partial_cache' });
        if (res.cleaned && typeof res.cleaned === 'object') {
          result = res.cleaned as { deletedCount: number; removedModels: string[] };
        }
      } catch {
        result = await cleanPartialOrphanedCache();
      }
    } else {
      result = await cleanPartialOrphanedCache();
      this.pushLog(
        'info',
        'CACHE',
        result.deletedCount > 0
          ? `Cleaned ${result.deletedCount} partial/orphaned file(s).`
          : 'No partial or orphaned files found in transformers-cache.',
      );
    }

    await this.refreshCacheInspection(true);
    return result;
  }

  public async clearCachedModels(): Promise<void> {
    if (this.worker) {
      try {
        await this.rpc({ type: 'clear_cache' });
      } catch {
        /* ignore */
      }
    }
    if (typeof caches !== 'undefined') {
      try {
        const names = await caches.keys();
        await Promise.all(
          names
            .filter((n) => n.toLowerCase().includes('transformers'))
            .map((n) => caches.delete(n)),
        );
      } catch {
        /* ignore */
      }
    }
    this.savePrefs({ earsCached: false, eyesCached: false });
    this.earsState = {
      ...this.earsState,
      status: 'not_downloaded',
      progress: 0,
      loadedBytes: 0,
      totalBytes: 0,
      cachedSizeMb: 0,
      cachedDtypes: [],
      isPartialCache: false,
      device: 'fallback',
      loadTimeMs: 0,
      lastLatencyMs: 0,
      error: null,
      activeFile: '',
    };
    this.eyesState = {
      ...this.eyesState,
      status: 'not_downloaded',
      progress: 0,
      loadedBytes: 0,
      totalBytes: 0,
      cachedSizeMb: 0,
      cachedDtypes: [],
      isPartialCache: false,
      device: 'fallback',
      loadTimeMs: 0,
      lastLatencyMs: 0,
      error: null,
      activeFile: '',
    };
    this.llmState = {
      ...this.llmState,
      status: 'not_downloaded',
      progress: 0,
      loadedBytes: 0,
      totalBytes: 0,
      cachedSizeMb: 0,
      cachedDtypes: [],
      isPartialCache: false,
      device: 'fallback',
      loadTimeMs: 0,
      lastLatencyMs: 0,
      lastTokensPerSec: null,
      error: null,
      activeFile: '',
    };
    this.pushLog('info', 'CACHE', 'Cleared all cached models from transformers-cache.');
    await this.refreshCacheInspection(true);
  }

  public async embedText(text: string): Promise<{
    vector: Float32Array;
    backend: 'onnx' | 'fallback';
    latencyMs: number;
  }> {
    const t0 = performance.now();
    if (this.earsState.status === 'ready') {
      try {
        const res = await this.rpc({
          type: 'embed_text',
          text,
          earsVariant: this.earsVariant,
          computeBackend: this.computeBackend,
        });
        const vec = res.vector as Float32Array;
        const ms = Number(res.latencyMs) || Math.max(1, Math.round(performance.now() - t0));
        this.earsState = {
          ...this.earsState,
          device: (res.device as OnnxBackendDevice) ?? this.earsState.device,
          dtype: String(res.dtype ?? this.earsState.dtype),
          lastLatencyMs: ms,
        };
        this.emit();
        return { vector: vec, backend: 'onnx', latencyMs: ms };
      } catch {
        // Fallback smoothly
      }
    }
    const vec = computeFallbackTextEmbedding(text);
    const ms = Math.max(1, Math.round(performance.now() - t0));
    return { vector: vec, backend: 'fallback', latencyMs: ms };
  }

  public async embedImage(
    rgba224: Uint8ClampedArray | null,
    grid20x20: Float32Array,
    geom8: Float32Array,
  ): Promise<{
    vector: Float32Array;
    backend: 'onnx' | 'fallback';
    latencyMs: number;
    encoderId: string;
  }> {
    const t0 = performance.now();
    if (rgba224 && this.eyesState.status === 'ready') {
      try {
        const copy = new Uint8ClampedArray(rgba224);
        const res = await this.rpc(
          {
            type: 'embed_image',
            rgba: copy,
            width: 224,
            height: 224,
            eyesVariant: this.eyesVariant,
            computeBackend: this.computeBackend,
          },
          [copy.buffer],
        );
        const vec = res.vector as Float32Array;
        const ms = Number(res.latencyMs) || Math.max(1, Math.round(performance.now() - t0));
        this.eyesState = {
          ...this.eyesState,
          device: (res.device as OnnxBackendDevice) ?? this.eyesState.device,
          dtype: String(res.dtype ?? this.eyesState.dtype),
          lastLatencyMs: ms,
        };
        this.emit();
        return { vector: vec, backend: 'onnx', latencyMs: ms, encoderId: this.eyesVariant };
      } catch {
        // Fallback smoothly
      }
    }
    const vec = computeFallbackImageEmbedding(grid20x20, geom8);
    const ms = Math.max(1, Math.round(performance.now() - t0));
    return { vector: vec, backend: 'fallback', latencyMs: ms, encoderId: 'fallback' };
  }

  public async scoreClipSketch(
    rgba224: Uint8ClampedArray | null,
    labels: string[],
    grid20x20: Float32Array,
    geom8: Float32Array,
    mode: 'sketch' | 'world_scene' = 'sketch',
  ): Promise<ClipSketchScoreResult> {
    const t0 = performance.now();
    if (rgba224 && this.eyesState.status === 'ready' && labels.length > 0) {
      try {
        const copy = new Uint8ClampedArray(rgba224);
        const res = await this.rpc(
          {
            type: 'score_clip_sketch',
            rgba: copy,
            width: 224,
            height: 224,
            labels,
            mode,
            eyesVariant: this.eyesVariant,
            computeBackend: this.computeBackend,
          },
          [copy.buffer],
        );
        const vec = res.vector as Float32Array;
        const scores = Array.isArray(res.scores)
          ? (res.scores as Array<{ label: string; score: number }>)
          : [];
        const ms = Number(res.latencyMs) || Math.max(1, Math.round(performance.now() - t0));
        const dev = (res.device as OnnxBackendDevice) ?? this.eyesState.device;
        this.eyesState = {
          ...this.eyesState,
          device: dev,
          dtype: String(res.dtype ?? this.eyesState.dtype),
          lastLatencyMs: ms,
        };
        this.emit();
        return { vector: vec, scores, backend: 'onnx', device: dev, latencyMs: ms };
      } catch {
        // Fallback smoothly
      }
    }
    const vec = computeFallbackImageEmbedding(grid20x20, geom8);
    const ms = Math.max(1, Math.round(performance.now() - t0));
    return { vector: vec, scores: [], backend: 'fallback', device: 'fallback', latencyMs: ms };
  }

  public async generateLocalLlmReply(
    systemPrompt: string,
    userPrompt: string,
    maxNewTokens = 56,
  ): Promise<{ text: string; latencyMs: number; tokensPerSec: number | null; model: string } | null> {
    if (!this.isLlmReady() || this.localLlmModel === 'none') return null;
    try {
      const res = await this.rpc({
        type: 'generate_llm',
        llmModel: this.localLlmModel,
        computeBackend: this.computeBackend,
        systemPrompt,
        userPrompt,
        maxNewTokens,
      });
      const text = cleanOfflineLlmSpeech(String(res.text ?? ''));
      if (!text) return null;
      const ms = Number(res.latencyMs) || 1;
      const tps = typeof res.tokensPerSec === 'number' ? res.tokensPerSec : null;
      this.llmState = {
        ...this.llmState,
        device: (res.device as OnnxBackendDevice) ?? this.llmState.device,
        dtype: String(res.dtype ?? this.llmState.dtype),
        lastLatencyMs: ms,
        lastTokensPerSec: tps,
      };
      this.emit();
      return { text, latencyMs: ms, tokensPerSec: tps, model: this.localLlmModel };
    } catch {
      return null;
    }
  }
}

export const onnxSenses = new OnnxSensesManager();
