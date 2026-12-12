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
  deleteSingleQuantizationFromCache,
  getDefaultQuantizationForModel,
  getValidQuantizationsForModel,
  inspectTransformersCache,
  isModelDtypeCached,
  isQuantizationDtype,
  QUANTIZATION_META,
  summarizeCacheEntries,
  type CachedModelSummary,
  type QuantizationDtype,
  type StorageEstimateInfo,
  type TransformersCacheReport,
} from './onnxCacheInspector';

import {
  buildCompactVoiceMessages,
  cleanOfflineLlmSpeech,
  estimateTokenCount,
  type CompactVoicePromptInput,
} from './voicePromptAndParser';
import {
  buildCognitiveMessages,
  parseCognitiveJsonPacket,
  type CognitivePacket,
  type CognitivePromptInput,
} from './cognitiveJsonSchema';
import { miNativeLlm } from './miNativeLlm';
import { miNativeSenses, NATIVE_SENSES_ENCODER_ID } from './miNativeSenses';
import {
  DEFAULT_UNIFIED_BACKEND,
  UNIFIED_ALLOWED_DTYPES,
  UNIFIED_EMBEDDING_MODEL_ID,
  UNIFIED_EMBED_DIM,
  coerceUnifiedDtype,
  type CrossModalMatchResult,
  type UnifiedBackendPref,
  type UnifiedTextPurpose,
} from './unifiedSensesUtils';

export {
  buildCompactVoiceMessages,
  cleanOfflineLlmSpeech,
  cleanPartialOrphanedCache,
  DEFAULT_UNIFIED_BACKEND,
  deleteModelFromTransformersCache,
  deleteSingleQuantizationFromCache,
  getDefaultQuantizationForModel,
  getValidQuantizationsForModel,
  inspectTransformersCache,
  isModelDtypeCached,
  QUANTIZATION_META,
  UNIFIED_ALLOWED_DTYPES,
  UNIFIED_EMBEDDING_MODEL_ID,
  UNIFIED_EMBED_DIM,
  type CachedModelSummary,
  type CompactVoicePromptInput,
  type CrossModalMatchResult,
  type QuantizationDtype,
  type StorageEstimateInfo,
  type TransformersCacheReport,
  type UnifiedBackendPref,
  type UnifiedTextPurpose,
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
export type LocalLlmModelId =
  | 'none'
  | 'lfm25_350m'
  | 'qwen25'
  | 'smollm2'
  | 'smollm2_135m'
  | 'qwen3'
  | 'gemma3';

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

export type SensesMode = 'classic' | 'unified';

export interface RuntimeLogEntry {
  id: number;
  ts: number;
  level: 'info' | 'ok' | 'warn' | 'error';
  category: 'HW' | 'EARS' | 'EYES' | 'UNIFIED' | 'LLM' | 'VOICE' | 'CACHE' | 'MEM';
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
  shortLabel: string;
  label: string;
  modelId: string;
  approxSizeMb: number;
  dtype: string;
  description: string;
  androidBadge: string;
  androidTone: 'safe' | 'caution' | 'desktop';
  androidWarning?: string;
}> = [
  {
    id: 'none',
    shortLabel: 'Neural',
    label: 'Built-In Fast Neural Voice (Lightest · Instant)',
    modelId: 'local-neural-9.2m',
    approxSizeMb: 0,
    dtype: 'fp32',
    description:
      'Zero extra download — instant grounded replies from Mi’s ~9.2M 4-tier brain & 3D World Model.',
    androidBadge: 'Instant · Zero RAM Overhead',
    androidTone: 'safe',
  },
  {
    id: 'lfm25_350m',
    shortLabel: 'LFM2.5-350M',
    label: '+ LFM2.5-350M Voice (q4f16/q4 · ~255–276 MB · Recommended APK)',
    modelId: 'onnx-community/LFM2.5-350M-ONNX',
    approxSizeMb: 265,
    dtype: 'q4f16',
    description:
      'Fast, grounded ChatML local voice running deterministically in an isolated worker (q4f16 ~255 MB on Adreno WebGPU, q4 ~276 MB on WebGPU/WASM).',
    androidBadge: 'Recommended for Android APK (Fast & Grounded)',
    androidTone: 'safe',
  },
  {
    id: 'qwen25',
    shortLabel: 'Qwen2.5-0.5B',
    label: '+ Qwen2.5-0.5B Voice (q4 · ~480 MB · High-RAM APK)',
    modelId: 'onnx-community/Qwen2.5-0.5B-Instruct',
    approxSizeMb: 480,
    dtype: 'q4f16',
    description:
      'Warm, crisp offline conversational voice grounded in Mi’s 3D world & memories.',
    androidBadge: 'High-RAM APK',
    androidTone: 'caution',
    androidWarning: 'Needs high WebView memory headroom on Android APKs; try LFM2.5-350M if reloaded.',
  },
  {
    id: 'smollm2',
    shortLabel: 'SmolLM2-360M',
    label: '+ SmolLM2-360M Voice (q4 · ~220 MB · Legacy / Light)',
    modelId: 'HuggingFaceTB/SmolLM2-360M-Instruct',
    approxSizeMb: 220,
    dtype: 'q4',
    description:
      'Legacy compact local voice running in an isolated worker alongside Mi’s 9.2M neural brain, Ears & Eyes.',
    androidBadge: 'Legacy / Light',
    androidTone: 'caution',
  },
  {
    id: 'smollm2_135m',
    shortLabel: 'SmolLM2-135M',
    label: '+ SmolLM2-135M Voice (q4 · ~95 MB · Legacy / Light)',
    modelId: 'HuggingFaceTB/SmolLM2-135M-Instruct',
    approxSizeMb: 95,
    dtype: 'q4',
    description:
      'Legacy ultra-light local voice running in an isolated worker alongside Mi’s 9.2M brain, Ears & Eyes.',
    androidBadge: 'Legacy / Light',
    androidTone: 'caution',
  },
  {
    id: 'qwen3',
    shortLabel: 'Qwen3-0.6B',
    label: '+ Qwen3-0.6B Voice (Desktop / Chrome · ~520 MB)',
    modelId: 'onnx-community/Qwen3-0.6B-ONNX',
    approxSizeMb: 520,
    dtype: 'q4f16',
    description:
      'Next-gen Qwen3 voice with thinking stripped cleanly for cozy comic speech bubbles.',
    androidBadge: 'Desktop / Chrome Only (May OOM Android WebView)',
    androidTone: 'desktop',
    androidWarning:
      'Android WebView enforces a strict per-renderer RAM cap; Qwen3-0.6B may reload Android APKs. Use LFM2.5-350M on mobile APK.',
  },
  {
    id: 'gemma3',
    shortLabel: 'Gemma 3 1B',
    label: '+ Gemma 3 1B Voice (Desktop / Chrome · ~850 MB)',
    modelId: 'onnx-community/gemma-3-1b-it-ONNX-GQA',
    approxSizeMb: 850,
    dtype: 'q4',
    description:
      'Flagship 1B local voice (safe q4 on WebGPU/WASM to prevent bf16 overflow) for rich dialogue.',
    androidBadge: 'Desktop / Chrome Only (May OOM Android WebView)',
    androidTone: 'desktop',
    androidWarning:
      'Gemma 3 1B exceeds most Android WebView memory limits and is recommended for Desktop Chrome / Edge only.',
  },
];

export type OnnxSenseStatus =
  | 'not_downloaded'
  | 'cached_on_disk'
  | 'loading_cache'
  | 'downloading'
  | 'compiling'
  | 'ready'
  | 'error';

export interface OnnxSenseState {
  id: 'ears' | 'eyes' | 'llm' | 'unified';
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
  selectedDtype: QuantizationDtype;
  availableDtypes: QuantizationDtype[];
  compileStartedAt: number | null;
  suggestedSwitchDtype: QuantizationDtype | null;
  loadTimeMs: number;
  lastLatencyMs: number;
  lastTokensPerSec: number | null;
  error: string | null;
  activeFile: string;
}

export interface OnnxProgressSlice {
  status: OnnxSenseStatus;
  progress: number;
  loadedBytes: number;
  totalBytes: number;
  compileStartedAt: number | null;
  activeFile: string;
}

export interface OnnxProgressSnapshot {
  ears: OnnxProgressSlice;
  eyes: OnnxProgressSlice;
  unified: OnnxProgressSlice;
  llm: OnnxProgressSlice;
}

export interface OnnxSensesSnapshot {
  ears: OnnxSenseState;
  eyes: OnnxSenseState;
  unified: OnnxSenseState;
  llm: OnnxSenseState;
  sensesMode: SensesMode;
  unifiedBackend: UnifiedBackendPref;
  lastCrossModalMatches: CrossModalMatchResult[];
  computeBackend: ComputeBackendPref;
  autoLoadCachedSenses: boolean;
  replaceOlderQuantization: boolean;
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
const VOICE_CRASH_GUARD_KEY = 'mi_voice_loading_crash_guard';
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

const SEMANTIC_STEM_ALIASES: ReadonlyArray<[RegExp, string]> = [
  [/\b(carousel|spinny|spinny\s+thing|spinning|merry[\s-]?go[\s-]?round|music[\s-]?box|striped|red[\s-]?and[\s-]?white|crank|wind[\s-]?up|waltz)\b/gi, ' __OBJ_CAROUSEL__ '],
  [/\b(gazebo|pavilion|lanterns?|lantern[\s-]?roof|canopy|octagonal|roof|pergola|shelter)\b/gi, ' __OBJ_GAZEBO__ __SIT_BENCH__ '],
  [/\b(dark|dim|gloomy|shadow|cant see|can't see|hard to see|turn on light|lamp|streetlamp|glow|bright)\b/gi, ' __LIGHT_LAMP__ '],
  [/\b(chime|wind[\s-]?chime|tree|sakura|branch|shiny tubes|ring|ting)\b/gi, ' __CHIME_TREE__ '],
  [/\b(boat|puddle|splash|sail|sailboat|water|pond|origami)\b/gi, ' __BOAT_PUDDLE__ '],
  [/\b(sprout|plant|seedling|pot|watering|watering[\s-]?can)\b/gi, ' __SPROUT_PLANT__ '],
  [/\b(garden|flower[\s-]?patch|flowers|bloom|blossom|daisy|rose|petal[\s-]?bed)\b/gi, ' __OBJ_GARDEN__ __CONCEPT_FLOWER__ '],
  [/\b(butterfly|butterflies|flutter|wings|moth|bug[\s-]?net|net)\b/gi, ' __OBJ_BUTTERFLY__ '],
  [/\b(ball|sphere|round|gray ball|white ball|bouncy|kick|roll)\b/gi, ' __OBJ_BALL__ '],
  [/\b(book|story|read|page|notebook|flip|sketchbook)\b/gi, ' __BOOK_STORY__ '],
  [/\b(sun|sky|cloud|moon|stars|horizon|crescent)\b/gi, ' __SUN_SKY__ '],
  [/\b(mail|letter|mailbox|postbox|post|message|note)\b/gi, ' __MAIL_NOTE__ '],
  [/\b(easel|board|drawing\s+board|sketchpad|canvas|painting|frame|stand)\b/gi, ' __OBJ_EASEL__ '],
  [/\b(floor|ground|feet|boots|under\s+you|down\s+there)\b/gi, ' __OBJ_GROUND__ '],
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
  private voiceWorker: Worker | null = null;
  private voiceWorkerFailed = false;
  private nextRpcId = 1;
  private nextLogId = 1;
  private pending = new Map<number, PendingRpc>();
  private voicePending = new Map<number, PendingRpc>();
  private listeners = new Set<() => void>();
  private progressListeners = new Set<() => void>();
  private busyListeners = new Set<() => void>();
  private lastBusyState = false;
  private progressSnapshotCache: OnnxProgressSnapshot | null = null;
  private onEarsReadyHooks = new Set<() => void>();
  private onEarsChangedHooks = new Set<() => void>();
  private onEyesReadyHooks = new Set<() => void>();
  private onEyesChangedHooks = new Set<() => void>();
  private snapshotCache: OnnxSensesSnapshot | null = null;

  private computeBackend: ComputeBackendPref = 'auto';
  private autoLoadCachedSenses = true;
  private replaceOlderQuantization = true;
  private storagePersisted: boolean | null = null;
  private cacheReport: TransformersCacheReport = summarizeCacheEntries([], undefined, true);
  private hardware: HardwareProbeReport = createEmptyHardwareReport();
  private runtimeLogs: RuntimeLogEntry[] = [];

  private sensesMode: SensesMode = 'classic';
  private unifiedBackend: UnifiedBackendPref = DEFAULT_UNIFIED_BACKEND;
  private lastCrossModalMatches: CrossModalMatchResult[] = [];
  private earsVariant: EarsModelVariant = 'bge_base';
  private eyesVariant: EyesModelVariant = 'clip_b16';
  private localLlmModel: LocalLlmModelId = 'none';

  // Deduplication promises + generation counters so Cancel immediately resets UI & ignores stale callbacks
  private earsLoadPromise: Promise<boolean> | null = null;
  private eyesLoadPromise: Promise<boolean> | null = null;
  private unifiedLoadPromise: Promise<boolean> | null = null;
  private llmLoadPromise: Promise<boolean> | null = null;
  private loadGen: Record<'ears' | 'eyes' | 'unified' | 'llm', number> = {
    ears: 0,
    eyes: 0,
    unified: 0,
    llm: 0,
  };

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
    selectedDtype: 'q8',
    availableDtypes: getValidQuantizationsForModel('ears', EARS_BGE_MODEL_ID),
    compileStartedAt: null,
    suggestedSwitchDtype: null,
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
    selectedDtype: 'q8',
    availableDtypes: getValidQuantizationsForModel('eyes', EYES_CLIP_B16_MODEL_ID),
    compileStartedAt: null,
    suggestedSwitchDtype: null,
    loadTimeMs: 0,
    lastLatencyMs: 0,
    lastTokensPerSec: null,
    error: null,
    activeFile: '',
  };

  private unifiedState: OnnxSenseState = {
    id: 'unified',
    label: 'Unified Senses (EmbeddingGemma 2 · 768d)',
    modelId: UNIFIED_EMBEDDING_MODEL_ID,
    approxSizeMb: 284,
    status: 'not_downloaded',
    progress: 0,
    loadedBytes: 0,
    totalBytes: 0,
    cachedSizeMb: 0,
    cachedDtypes: [],
    isPartialCache: false,
    device: 'fallback',
    dtype: 'q4',
    selectedDtype: 'q4',
    availableDtypes: [...UNIFIED_ALLOWED_DTYPES],
    compileStartedAt: null,
    suggestedSwitchDtype: null,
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
    dtype: 'q4',
    selectedDtype: 'q4',
    availableDtypes: ['q4', 'q8'],
    compileStartedAt: null,
    suggestedSwitchDtype: null,
    loadTimeMs: 0,
    lastLatencyMs: 0,
    lastTokensPerSec: null,
    error: null,
    activeFile: '',
  };

  constructor() {
    this.restorePrefs();
    miNativeLlm.setLogSink((level, category, message) => {
      this.pushLog(level, category, message);
      this.emit();
    });
    miNativeSenses.setLogSink((level, category, message) => {
      this.pushLog(level, category, message);
      this.emit();
    });
    miNativeSenses.onStatusChange((ready) => {
      if (ready) {
        // Automatically dispose WebView BGE / CLIP / EmbeddingGemma ONNX workers to free WebView RAM
        void this.unloadEars();
        void this.unloadEyes();
        void this.unloadUnifiedSenses();
        this.onEarsReadyHooks.forEach((fn) => fn());
        this.onEyesReadyHooks.forEach((fn) => fn());
      }
      this.onEarsChangedHooks.forEach((fn) => fn());
      this.onEyesChangedHooks.forEach((fn) => fn());
      this.emit();
    });
    if (typeof window !== 'undefined') {
      this.checkVoiceCrashGuardOnStartup();
      void this.requestStoragePersistenceOnce();
      void this.probeHardwareMainThreadQuietly();
    }
  }

  private checkVoiceCrashGuardOnStartup(): void {
    if (typeof window === 'undefined') return;
    try {
      const crashedModel = window.localStorage.getItem(VOICE_CRASH_GUARD_KEY);
      if (crashedModel) {
        window.localStorage.removeItem(VOICE_CRASH_GUARD_KEY);
        this.pushLog(
          'warn',
          'LLM',
          `Crash-Loop Sentinel: "${crashedModel}" exceeded Android WebView / browser memory cap during last load. Skipped auto-load to keep Mi crash-free — switch to LFM2.5-350M or Built-In Fast Neural Voice.`,
        );
      }
    } catch {
      /* ignore storage restrictions */
    }
  }

  private setVoiceCrashGuard(modelLabel: string | null): void {
    if (typeof window === 'undefined') return;
    try {
      if (modelLabel) {
        window.localStorage.setItem(VOICE_CRASH_GUARD_KEY, modelLabel);
      } else {
        window.localStorage.removeItem(VOICE_CRASH_GUARD_KEY);
      }
    } catch {
      /* ignore */
    }
  }

  public logVoiceFact(verifiedFact: string): void {
    const clean = verifiedFact.replace(/[\r\n]+/g, ' ').trim();
    if (!clean) return;
    this.pushLog('info', 'VOICE', `[VOICE FACT] ${clean}`);
    this.emit();
  }

  public logVoiceRaw(modelName: string, rawReply: string): void {
    const cleanModel = modelName.trim() || 'VoiceLLM';
    const cleanRaw = rawReply.replace(/[\r\n]+/g, ' ').trim();
    this.pushLog('info', 'VOICE', `[VOICE RAW] (${cleanModel}) "${cleanRaw}"`);
    this.emit();
  }

  public logVoiceGuardRejection(rawReply: string): void {
    const cleanRaw = rawReply.replace(/[\r\n]+/g, ' ').trim();
    this.pushLog(
      'warn',
      'VOICE',
      `[VOICE GUARD] Rejected off-topic LLM reply: "${cleanRaw}" -> using grounded fact`,
    );
    this.emit();
  }

  public logVoiceReply(source: string, tokenCount: number, detail?: string): void {
    const cleanSource = source.trim() || 'Neural';
    const tokStr = `${Math.max(1, Math.round(tokenCount))} tok`;
    const suffix = detail ? ` · ${detail}` : '';
    this.pushLog('ok', 'VOICE', `[VOICE: ${cleanSource}] ${tokStr}${suffix}`);
    this.emit();
  }

  public logMemoryEvent(message: string): void {
    const clean = message.replace(/[\r\n]+/g, ' ').trim();
    if (!clean) return;
    this.pushLog('ok', 'MEM', clean);
    this.emit();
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
        replaceOlderQuantization: boolean;
        sensesMode: SensesMode;
        unifiedBackend: UnifiedBackendPref;
        unifiedDtype: QuantizationDtype;
        earsVariant: EarsModelVariant;
        eyesVariant: EyesModelVariant;
        localLlmModel: LocalLlmModelId;
        earsDtype: QuantizationDtype;
        eyesDtype: QuantizationDtype;
        llmDtype: QuantizationDtype;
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
      if (typeof p.replaceOlderQuantization === 'boolean') {
        this.replaceOlderQuantization = p.replaceOlderQuantization;
      }
      if (p.sensesMode === 'classic' || p.sensesMode === 'unified') {
        this.sensesMode = p.sensesMode;
      }
      if (p.unifiedBackend === 'wasm' || p.unifiedBackend === 'webgpu') {
        this.unifiedBackend = p.unifiedBackend;
      }
      if (p.unifiedDtype) {
        const safeDtype = coerceUnifiedDtype(p.unifiedDtype);
        this.unifiedState = {
          ...this.unifiedState,
          selectedDtype: safeDtype,
          dtype: safeDtype,
          approxSizeMb: safeDtype === 'q8' ? 520 : 284,
        };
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
        p.localLlmModel === 'lfm25_350m' ||
        p.localLlmModel === 'smollm2_135m' ||
        p.localLlmModel === 'smollm2' ||
        p.localLlmModel === 'qwen25' ||
        p.localLlmModel === 'qwen3' ||
        p.localLlmModel === 'gemma3'
      ) {
        this.localLlmModel = p.localLlmModel;
        this.applyLlmMetadata();
      }
      if (p.earsDtype && isQuantizationDtype(p.earsDtype)) {
        const valid = getValidQuantizationsForModel('ears', this.earsState.modelId);
        if (valid.includes(p.earsDtype)) {
          this.earsState = { ...this.earsState, selectedDtype: p.earsDtype, dtype: p.earsDtype };
        }
      }
      if (p.eyesDtype && isQuantizationDtype(p.eyesDtype)) {
        const valid = getValidQuantizationsForModel('eyes', this.eyesState.modelId);
        if (valid.includes(p.eyesDtype)) {
          this.eyesState = { ...this.eyesState, selectedDtype: p.eyesDtype, dtype: p.eyesDtype };
        }
      }
      if (p.llmDtype && isQuantizationDtype(p.llmDtype) && this.localLlmModel !== 'none') {
        const valid = getValidQuantizationsForModel('llm', this.llmState.modelId);
        if (valid.includes(p.llmDtype)) {
          this.llmState = { ...this.llmState, selectedDtype: p.llmDtype, dtype: p.llmDtype };
        }
      }
    } catch {
      /* ignore corrupt prefs */
    }
  }

  private loadPrefs(): Record<string, unknown> {
    if (typeof window === 'undefined') return {};
    try {
      const raw = window.localStorage.getItem(PREF_KEY);
      return raw ? (JSON.parse(raw) as Record<string, unknown>) : {};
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
          replaceOlderQuantization: this.replaceOlderQuantization,
          sensesMode: this.sensesMode,
          unifiedBackend: this.unifiedBackend,
          unifiedDtype: this.unifiedState.selectedDtype,
          earsVariant: this.earsVariant,
          eyesVariant: this.eyesVariant,
          localLlmModel: this.localLlmModel,
          earsDtype: this.earsState.selectedDtype,
          eyesDtype: this.eyesState.selectedDtype,
          llmDtype: this.llmState.selectedDtype,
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
    const selectedDtypeIsCached = isModelDtypeCached(
      this.cacheReport,
      state.modelId,
      state.selectedDtype,
    );

    const isActiveOrBusy =
      state.status === 'ready' ||
      state.status === 'downloading' ||
      state.status === 'loading_cache' ||
      state.status === 'compiling';

    let nextStatus = state.status;
    let nextError = state.error;
    let nextSuggested = state.suggestedSwitchDtype;

    if (!isActiveOrBusy) {
      if (state.status === 'error' && !options.clearError) {
        nextStatus = 'error';
      } else {
        nextStatus = selectedDtypeIsCached ? 'cached_on_disk' : 'not_downloaded';
        if (options.clearError) {
          nextError = null;
          nextSuggested = null;
        }
      }
    }

    return {
      ...state,
      status: nextStatus,
      dtype: state.status === 'ready' ? state.dtype : state.selectedDtype,
      cachedSizeMb,
      cachedDtypes,
      isPartialCache,
      error: nextError,
      suggestedSwitchDtype: nextSuggested,
    };
  }

  private reconcileStatesFromCacheReport(clearErrors = false): void {
    this.earsState = this.reconcileSingleSense(this.earsState, { clearError: clearErrors });
    this.eyesState = this.reconcileSingleSense(this.eyesState, { clearError: clearErrors });
    this.unifiedState = this.reconcileSingleSense(this.unifiedState, { clearError: clearErrors });
    this.llmState = this.reconcileSingleSense(this.llmState, {
      clearError: clearErrors,
      skipCacheStatus: this.localLlmModel === 'none',
    });
  }

  /**
   * Read-only inspection of `transformers-cache` (ZERO network calls!).
   * Runs automatically on startup and whenever `Settings -> Mind` or `Files` opens.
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

  public setReplaceOlderQuantization(enabled: boolean): void {
    if (this.replaceOlderQuantization === enabled) return;
    this.replaceOlderQuantization = enabled;
    this.savePrefs({ replaceOlderQuantization: enabled });
    this.pushLog(
      'info',
      'CACHE',
      `Replace older quantization when switching dtype set to ${enabled ? 'On' : 'Off'}.`,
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
      `  - Unified (${this.unifiedState.modelId}): ${this.unifiedState.status} | ${formatBackendLabel(this.unifiedState.device)} | ${this.unifiedState.dtype} | ${this.unifiedState.lastLatencyMs}ms`,
      `  - Voice LLM (${this.llmState.modelId}): ${this.llmState.status} | ${formatBackendLabel(this.llmState.device)} | ${this.llmState.dtype} | ${this.llmState.lastTokensPerSec ? `${this.llmState.lastTokensPerSec} tok/s` : `${this.llmState.lastLatencyMs}ms`}`,
      `--- Event Log (${this.runtimeLogs.length}) ---`,
    ];
    return [...header, ...this.runtimeLogs.map(formatRuntimeLogLine)].join('\n');
  }

  private applyEarsMetadata(): void {
    const opt = EARS_MODEL_OPTIONS.find((o) => o.id === this.earsVariant) ?? EARS_MODEL_OPTIONS[1];
    const valid = getValidQuantizationsForModel('ears', opt.modelId);
    const nextDtype = valid.includes(this.earsState.selectedDtype)
      ? this.earsState.selectedDtype
      : getDefaultQuantizationForModel(
          'ears',
          opt.modelId,
          this.hardware.webgpu.available,
          this.hardware.webgpu.shaderF16,
        );
    this.earsState = {
      ...this.earsState,
      label: `Semantic Ears (${opt.shortLabel})`,
      modelId: opt.modelId,
      approxSizeMb: opt.approxSizeMb,
      availableDtypes: valid,
      selectedDtype: nextDtype,
      dtype: nextDtype,
    };
  }

  private applyEyesMetadata(): void {
    const opt = EYES_MODEL_OPTIONS.find((o) => o.id === this.eyesVariant) ?? EYES_MODEL_OPTIONS[1];
    const valid = getValidQuantizationsForModel('eyes', opt.modelId);
    const nextDtype = valid.includes(this.eyesState.selectedDtype)
      ? this.eyesState.selectedDtype
      : getDefaultQuantizationForModel(
          'eyes',
          opt.modelId,
          this.hardware.webgpu.available,
          this.hardware.webgpu.shaderF16,
        );
    this.eyesState = {
      ...this.eyesState,
      label: `Visual Eyes (${opt.shortLabel})`,
      modelId: opt.modelId,
      approxSizeMb: opt.approxSizeMb,
      availableDtypes: valid,
      selectedDtype: nextDtype,
      dtype: nextDtype,
    };
  }

  private applyLlmMetadata(): void {
    const opt = LOCAL_LLM_OPTIONS.find((o) => o.id === this.localLlmModel) ?? LOCAL_LLM_OPTIONS[0];
    if (this.localLlmModel === 'none') {
      this.llmState = {
        ...this.llmState,
        label: opt.label,
        modelId: opt.modelId,
        approxSizeMb: opt.approxSizeMb,
        availableDtypes: ['q4', 'q8'],
        selectedDtype: 'q4',
        dtype: 'fp32',
      };
      return;
    }
    const valid = getValidQuantizationsForModel('llm', opt.modelId);
    const defaultDtype = getDefaultQuantizationForModel(
      'llm',
      opt.modelId,
      this.hardware.webgpu.available,
      this.hardware.webgpu.shaderF16,
    );
    const nextDtype = valid.includes(this.llmState.selectedDtype)
      ? this.llmState.selectedDtype
      : defaultDtype;
    this.llmState = {
      ...this.llmState,
      label: opt.label,
      modelId: opt.modelId,
      approxSizeMb: opt.approxSizeMb,
      availableDtypes: valid,
      selectedDtype: nextDtype,
      dtype: nextDtype,
    };
  }

  public subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  public subscribeProgress(fn: () => void): () => void {
    this.progressListeners.add(fn);
    return () => {
      this.progressListeners.delete(fn);
    };
  }

  public subscribeBusy(fn: () => void): () => void {
    this.busyListeners.add(fn);
    return () => {
      this.busyListeners.delete(fn);
    };
  }

  private static isSenseBusyState(st: OnnxSenseState): boolean {
    return (
      st.status === 'downloading' ||
      st.status === 'loading_cache' ||
      st.status === 'compiling'
    );
  }

  public isAnyModelBusy(): boolean {
    return (
      OnnxSensesManager.isSenseBusyState(this.earsState) ||
      OnnxSensesManager.isSenseBusyState(this.eyesState) ||
      OnnxSensesManager.isSenseBusyState(this.unifiedState) ||
      OnnxSensesManager.isSenseBusyState(this.llmState)
    );
  }

  private buildProgressSnapshot(): OnnxProgressSnapshot {
    const pick = (s: OnnxSenseState): OnnxProgressSlice => ({
      status: s.status,
      progress: s.progress,
      loadedBytes: s.loadedBytes,
      totalBytes: s.totalBytes,
      compileStartedAt: s.compileStartedAt,
      activeFile: s.activeFile,
    });
    return {
      ears: pick(this.earsState),
      eyes: pick(this.eyesState),
      unified: pick(this.unifiedState),
      llm: pick(this.llmState),
    };
  }

  public getProgressSnapshot(): OnnxProgressSnapshot {
    if (!this.progressSnapshotCache) {
      this.progressSnapshotCache = this.buildProgressSnapshot();
    }
    return this.progressSnapshotCache;
  }

  private emitProgressOnly(): void {
    this.progressSnapshotCache = this.buildProgressSnapshot();
    this.progressListeners.forEach((fn) => fn());
  }

  private notifyBusyIfChanged(): void {
    const busy = this.isAnyModelBusy();
    if (busy !== this.lastBusyState) {
      this.lastBusyState = busy;
      this.busyListeners.forEach((fn) => fn());
    }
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

  public onEyesReady(fn: () => void): () => void {
    this.onEyesReadyHooks.add(fn);
    return () => {
      this.onEyesReadyHooks.delete(fn);
    };
  }

  public onEyesChanged(fn: () => void): () => void {
    this.onEyesChangedHooks.add(fn);
    return () => {
      this.onEyesChangedHooks.delete(fn);
    };
  }

  private computeEstimatedRamMb(): number {
    let total = 37;
    if (this.unifiedState.status === 'ready') {
      total += this.unifiedState.approxSizeMb;
    } else {
      if (this.earsState.status === 'ready') total += this.earsState.approxSizeMb;
      if (this.eyesState.status === 'ready') total += this.eyesState.approxSizeMb;
    }
    if (this.llmState.status === 'ready') total += this.llmState.approxSizeMb;
    return total;
  }

  private resolveActiveBackend(): OnnxRuntimeBackend {
    for (const s of [this.unifiedState, this.earsState, this.eyesState, this.llmState]) {
      if (s.status === 'ready' && s.device !== 'fallback') {
        return s.device;
      }
    }
    const chain = buildBackendFallbackChain(this.computeBackend, this.hardware);
    return chain[0] ?? 'wasm';
  }

  private emit(): void {
    this.snapshotCache = {
      ears: {
        ...this.earsState,
        cachedDtypes: [...this.earsState.cachedDtypes],
        availableDtypes: [...this.earsState.availableDtypes],
      },
      eyes: {
        ...this.eyesState,
        cachedDtypes: [...this.eyesState.cachedDtypes],
        availableDtypes: [...this.eyesState.availableDtypes],
      },
      unified: {
        ...this.unifiedState,
        cachedDtypes: [...this.unifiedState.cachedDtypes],
        availableDtypes: [...this.unifiedState.availableDtypes],
      },
      llm: {
        ...this.llmState,
        cachedDtypes: [...this.llmState.cachedDtypes],
        availableDtypes: [...this.llmState.availableDtypes],
      },
      sensesMode: this.sensesMode,
      unifiedBackend: this.unifiedBackend,
      lastCrossModalMatches: this.lastCrossModalMatches.map((m) => ({ ...m })),
      computeBackend: this.computeBackend,
      autoLoadCachedSenses: this.autoLoadCachedSenses,
      replaceOlderQuantization: this.replaceOlderQuantization,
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
    this.progressSnapshotCache = this.buildProgressSnapshot();
    this.notifyBusyIfChanged();
    this.progressListeners.forEach((fn) => fn());
    this.listeners.forEach((fn) => fn());
  }

  public getSnapshot(): OnnxSensesSnapshot {
    if (!this.snapshotCache) this.emit();
    return this.snapshotCache!;
  }

  public isUnifiedReady(): boolean {
    return miNativeSenses.isReady() || this.unifiedState.status === 'ready';
  }

  public isEarsReady(): boolean {
    return this.isUnifiedReady() || this.earsState.status === 'ready';
  }

  public isEyesReady(): boolean {
    return this.isUnifiedReady() || this.eyesState.status === 'ready';
  }

  public isLlmReady(): boolean {
    return this.localLlmModel !== 'none' && this.llmState.status === 'ready';
  }

  public getActiveEyesEncoderId(): string {
    if (miNativeSenses.isReady()) return NATIVE_SENSES_ENCODER_ID;
    if (this.unifiedState.status === 'ready') return this.unifiedState.modelId;
    return this.eyesState.status === 'ready' ? this.eyesState.modelId : 'fallback';
  }

  public getActiveEarsEncoderId(): string {
    if (miNativeSenses.isReady()) return NATIVE_SENSES_ENCODER_ID;
    if (this.unifiedState.status === 'ready') return this.unifiedState.modelId;
    return this.earsState.status === 'ready' ? this.earsState.modelId : 'fallback';
  }

  public setLastCrossModalMatches(matches: CrossModalMatchResult[]): void {
    this.lastCrossModalMatches = matches.slice(0, 4).map((m) => ({ ...m }));
    this.emit();
  }

  public setSensesMode(mode: SensesMode): void {
    if (this.sensesMode === mode) return;
    this.sensesMode = mode;
    this.savePrefs({ sensesMode: mode });
    this.pushLog(
      'info',
      'UNIFIED',
      mode === 'unified'
        ? 'Senses Mode set to Unified Multimodal (EmbeddingGemma 2 · Shared 768d Vision + Language).'
        : 'Senses Mode set to Classic Separate Senses (BGE Ears + CLIP Eyes).',
    );
    this.emit();
  }

  public setUnifiedBackend(backend: UnifiedBackendPref): void {
    if (this.unifiedBackend === backend) return;
    this.unifiedBackend = backend;
    if (this.unifiedState.status === 'ready' && this.worker) {
      void this.rpc({ type: 'dispose_unified' }).catch(() => {});
      this.unifiedState = {
        ...this.unifiedState,
        status: 'not_downloaded',
        progress: 0,
        loadedBytes: 0,
        totalBytes: 0,
        device: 'fallback',
        compileStartedAt: null,
        suggestedSwitchDtype: null,
        error: null,
        activeFile: '',
      };
    }
    this.reconcileStatesFromCacheReport(true);
    this.savePrefs({ unifiedBackend: backend });
    this.pushLog(
      'info',
      'UNIFIED',
      backend === 'wasm'
        ? 'EmbeddingGemma 2 backend set to Bundled WASM (60 FPS smooth mode, Adreno GPU free for 3D).'
        : 'EmbeddingGemma 2 backend set to WebGPU (Fastest Glance).',
    );
    this.emit();
  }

  public setUnifiedDtype(dtype: QuantizationDtype): void {
    const safe = coerceUnifiedDtype(dtype);
    if (this.unifiedState.selectedDtype === safe) return;
    if (this.unifiedState.status === 'ready' && this.worker) {
      void this.rpc({ type: 'dispose_unified' }).catch(() => {});
    }
    this.unifiedState = {
      ...this.unifiedState,
      status: 'not_downloaded',
      selectedDtype: safe,
      dtype: safe,
      approxSizeMb: safe === 'q8' ? 520 : 284,
      progress: 0,
      loadedBytes: 0,
      totalBytes: 0,
      device: 'fallback',
      compileStartedAt: null,
      suggestedSwitchDtype: null,
      error: null,
      activeFile: '',
    };
    this.reconcileStatesFromCacheReport(true);
    this.savePrefs({ unifiedDtype: safe });
    this.pushLog('info', 'UNIFIED', `EmbeddingGemma 2 quantization set to ${safe} (fp16/q4f16 blocked).`);
    this.emit();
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
    const wasUnifiedReady = this.unifiedState.status === 'ready';
    const wasLlmReady = this.llmState.status === 'ready';
    if (this.worker) {
      if (wasEarsReady) void this.rpc({ type: 'dispose_ears' }).catch(() => {});
      if (wasEyesReady) void this.rpc({ type: 'dispose_eyes' }).catch(() => {});
      if (wasUnifiedReady) void this.rpc({ type: 'dispose_unified' }).catch(() => {});
    }
    if (this.voiceWorker && wasLlmReady) {
      void this.voiceRpc({ type: 'unload_llm' }).catch(() => {});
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
    if (wasUnifiedReady) {
      this.unifiedState = {
        ...this.unifiedState,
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
    this.onEyesChangedHooks.forEach((fn) => fn());
    // Only auto-load when switching tiers if the newly selected model is ALREADY cached on disk
    if (wasReady && this.eyesState.status === 'cached_on_disk') {
      void this.loadEyes();
    }
  }

  public setLocalLlmModel(model: LocalLlmModelId): void {
    if (this.localLlmModel === model) return;
    this.localLlmModel = model;
    if (this.voiceWorker) {
      void this.voiceRpc({ type: 'unload_llm' }).catch(() => {});
    }
    const opt = LOCAL_LLM_OPTIONS.find((o) => o.id === model) ?? LOCAL_LLM_OPTIONS[0];
    const defaultDtype: QuantizationDtype =
      model === 'none'
        ? 'q4'
        : getDefaultQuantizationForModel(
            'llm',
            opt.modelId,
            this.hardware.webgpu.available,
            this.hardware.webgpu.shaderF16,
          );
    this.llmState = {
      ...this.llmState,
      status: 'not_downloaded',
      progress: 0,
      loadedBytes: 0,
      totalBytes: 0,
      device: 'fallback',
      selectedDtype: defaultDtype,
      dtype: model === 'none' ? 'fp32' : defaultDtype,
      compileStartedAt: null,
      suggestedSwitchDtype: null,
      error: null,
      activeFile: '',
      lastTokensPerSec: null,
    };
    this.applyLlmMetadata();
    this.reconcileStatesFromCacheReport(true);
    this.savePrefs({ localLlmModel: model, llmDtype: this.llmState.selectedDtype });
    this.emit();
  }

  public setEarsDtype(dtype: QuantizationDtype): void {
    if (this.earsState.selectedDtype === dtype) return;
    if (!this.earsState.availableDtypes.includes(dtype)) return;
    if (this.earsState.status === 'ready' && this.worker) {
      void this.rpc({ type: 'dispose_ears' }).catch(() => {});
    }
    this.earsState = {
      ...this.earsState,
      status: 'not_downloaded',
      selectedDtype: dtype,
      dtype,
      progress: 0,
      loadedBytes: 0,
      totalBytes: 0,
      device: 'fallback',
      compileStartedAt: null,
      suggestedSwitchDtype: null,
      error: null,
      activeFile: '',
    };
    this.reconcileStatesFromCacheReport(true);
    this.savePrefs({ earsDtype: dtype });
    this.pushLog('info', 'EARS', `Quantization set to ${dtype}.`);
    this.emit();
  }

  public setEyesDtype(dtype: QuantizationDtype): void {
    if (this.eyesState.selectedDtype === dtype) return;
    if (!this.eyesState.availableDtypes.includes(dtype)) return;
    if (this.eyesState.status === 'ready' && this.worker) {
      void this.rpc({ type: 'dispose_eyes' }).catch(() => {});
    }
    this.eyesState = {
      ...this.eyesState,
      status: 'not_downloaded',
      selectedDtype: dtype,
      dtype,
      progress: 0,
      loadedBytes: 0,
      totalBytes: 0,
      device: 'fallback',
      compileStartedAt: null,
      suggestedSwitchDtype: null,
      error: null,
      activeFile: '',
    };
    this.reconcileStatesFromCacheReport(true);
    this.savePrefs({ eyesDtype: dtype });
    this.pushLog('info', 'EYES', `Quantization set to ${dtype}.`);
    this.emit();
  }

  public setLlmDtype(dtype: QuantizationDtype): void {
    if (this.localLlmModel === 'none') return;
    if (this.llmState.selectedDtype === dtype) return;
    if (!this.llmState.availableDtypes.includes(dtype)) return;
    if (this.llmState.status === 'ready' && this.voiceWorker) {
      void this.voiceRpc({ type: 'unload_llm' }).catch(() => {});
    }
    this.llmState = {
      ...this.llmState,
      status: 'not_downloaded',
      selectedDtype: dtype,
      dtype,
      progress: 0,
      loadedBytes: 0,
      totalBytes: 0,
      device: 'fallback',
      compileStartedAt: null,
      suggestedSwitchDtype: null,
      error: null,
      activeFile: '',
      lastTokensPerSec: null,
    };
    this.reconcileStatesFromCacheReport(true);
    this.savePrefs({ llmDtype: dtype });
    this.pushLog('info', 'LLM', `Quantization set to ${dtype}.`);
    this.emit();
  }

  public async probeAvailableDtypes(kind: 'ears' | 'eyes' | 'llm'): Promise<QuantizationDtype[]> {
    const state = kind === 'ears' ? this.earsState : kind === 'eyes' ? this.eyesState : this.llmState;
    if (kind === 'llm' && this.localLlmModel === 'none') return state.availableDtypes;
    try {
      const res =
        kind === 'llm'
          ? await this.voiceRpc({
              type: 'probe_available_dtypes',
              modelId: state.modelId,
            })
          : await this.rpc({
              type: 'probe_available_dtypes',
              kind,
              modelId: state.modelId,
            });
      if (Array.isArray(res.dtypes) && res.dtypes.length > 0) {
        const valid = (res.dtypes as string[]).filter(isQuantizationDtype);
        if (valid.length > 0) {
          if (kind === 'ears' && this.earsState.modelId === state.modelId) {
            this.earsState = { ...this.earsState, availableDtypes: valid };
          } else if (kind === 'eyes' && this.eyesState.modelId === state.modelId) {
            this.eyesState = { ...this.eyesState, availableDtypes: valid };
          } else if (kind === 'llm' && this.llmState.modelId === state.modelId) {
            this.llmState = { ...this.llmState, availableDtypes: valid };
          }
          this.emit();
          return valid;
        }
      }
    } catch {
      /* offline or unavailable — keep curated list */
    }
    return state.availableDtypes;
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
          const sense = msg.sense as 'ears' | 'eyes' | 'unified' | 'llm';
          const phase: 'loading_cache' | 'downloading' | 'compiling' =
            msg.phase === 'compiling'
              ? 'compiling'
              : msg.phase === 'loading_cache'
                ? 'loading_cache'
                : 'downloading';
          const progress = Number(msg.progress) || 0;
          const loadedBytes = Number(msg.loadedBytes) || 0;
          const totalBytes = Number(msg.totalBytes) || 0;
          const file = String(msg.file ?? '');
          const statusText = String(msg.statusText ?? '');
          const activeLabel =
            phase === 'compiling'
              ? 'Compiling / Initializing...'
              : phase === 'loading_cache'
                ? statusText || 'Loading from local cache...'
                : file || statusText;

          let phaseChanged = false;
          const applyProgress = (prev: OnnxSenseState): OnnxSenseState => {
            // Ignore stale progress messages once a load has been cancelled or completed
            if (
              prev.status !== 'downloading' &&
              prev.status !== 'loading_cache' &&
              prev.status !== 'compiling'
            ) {
              return prev;
            }
            if (prev.status !== phase) {
              phaseChanged = true;
            }
            return {
              ...prev,
              status: phase,
              progress,
              loadedBytes,
              totalBytes,
              compileStartedAt:
                phase === 'compiling'
                  ? (prev.compileStartedAt ?? Date.now())
                  : null,
              activeFile: activeLabel,
            };
          };

          if (sense === 'ears') {
            this.earsState = applyProgress(this.earsState);
          } else if (sense === 'eyes') {
            this.eyesState = applyProgress(this.eyesState);
          } else if (sense === 'unified') {
            this.unifiedState = applyProgress(this.unifiedState);
          } else if (sense === 'llm') {
            this.llmState = applyProgress(this.llmState);
          }
          // Isolate percentage ticks inside Settings progress listeners so 3D HUD & App don't re-render;
          // only emit globally when the lifecycle phase itself transitions (e.g. downloading -> compiling).
          if (phaseChanged) {
            this.emit();
          } else {
            this.emitProgressOnly();
          }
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
            suggestedSwitchDtype?: QuantizationDtype | null;
          };
          if (msg.aborted) {
            err.name = 'AbortError';
            err.aborted = true;
          }
          if (typeof msg.suggestedSwitchDtype === 'string' && isQuantizationDtype(msg.suggestedSwitchDtype)) {
            err.suggestedSwitchDtype = msg.suggestedSwitchDtype;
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

  private ensureVoiceWorker(): Worker | null {
    if (typeof window === 'undefined' || typeof Worker === 'undefined') return null;
    if (this.voiceWorkerFailed) return null;
    if (this.voiceWorker) return this.voiceWorker;
    try {
      const w = new Worker(new URL('./voiceWorker.ts', import.meta.url), {
        type: 'module',
      });
      w.onmessage = (event: MessageEvent<Record<string, unknown>>) => {
        const msg = event.data;
        if (!msg) return;
        if (msg.type === 'runtime_log') {
          this.pushLog(
            (msg.level as RuntimeLogEntry['level']) ?? 'info',
            (msg.category as RuntimeLogEntry['category']) ?? 'LLM',
            String(msg.message ?? ''),
            Number(msg.ts) || Date.now(),
          );
          this.emit();
          return;
        }
        if (msg.type === 'progress') {
          const phase: 'loading_cache' | 'downloading' | 'compiling' =
            msg.phase === 'compiling'
              ? 'compiling'
              : msg.phase === 'loading_cache'
                ? 'loading_cache'
                : 'downloading';
          const progress = Number(msg.progress) || 0;
          const loadedBytes = Number(msg.loadedBytes) || 0;
          const totalBytes = Number(msg.totalBytes) || 0;
          const file = String(msg.file ?? '');
          const statusText = String(msg.statusText ?? '');
          const activeLabel =
            phase === 'compiling'
              ? 'Compiling / Initializing...'
              : phase === 'loading_cache'
                ? statusText || 'Loading from local cache...'
                : file || statusText;

          if (
            this.llmState.status === 'downloading' ||
            this.llmState.status === 'loading_cache' ||
            this.llmState.status === 'compiling'
          ) {
            const phaseChanged = this.llmState.status !== phase;
            this.llmState = {
              ...this.llmState,
              status: phase,
              progress,
              loadedBytes,
              totalBytes,
              compileStartedAt:
                phase === 'compiling'
                  ? (this.llmState.compileStartedAt ?? Date.now())
                  : null,
              activeFile: activeLabel,
            };
            if (phaseChanged) {
              this.emit();
            } else {
              this.emitProgressOnly();
            }
          }
          return;
        }
        const id = Number(msg.id);
        const entry = this.voicePending.get(id);
        if (!entry) return;
        this.voicePending.delete(id);
        if (msg.ok) {
          entry.resolve(msg);
        } else {
          const err = new Error(String(msg.error ?? 'Voice worker error')) as Error & {
            aborted?: boolean;
            suggestedSwitchDtype?: QuantizationDtype | null;
          };
          if (msg.aborted) {
            err.name = 'AbortError';
            err.aborted = true;
          }
          if (typeof msg.suggestedSwitchDtype === 'string' && isQuantizationDtype(msg.suggestedSwitchDtype)) {
            err.suggestedSwitchDtype = msg.suggestedSwitchDtype;
          }
          entry.reject(err);
        }
      };
      w.onerror = () => {
        this.voiceWorker = null;
        this.setVoiceCrashGuard(null);
        this.pushLog(
          'error',
          'LLM',
          'Isolated Voice Worker stopped (OOM/crash) — Ears & Eyes remain unaffected; Built-In Fast Neural Voice active.',
        );
        this.voicePending.forEach((p) => p.reject(new Error('Voice worker crashed')));
        this.voicePending.clear();
        this.llmLoadPromise = null;
        this.llmState = {
          ...this.llmState,
          status: 'error',
          progress: 0,
          loadedBytes: 0,
          totalBytes: 0,
          device: 'fallback',
          compileStartedAt: null,
          error: 'Voice worker ran out of memory — try SmolLM2-135M or Built-In Fast Neural Voice.',
          activeFile: '',
        };
        this.emit();
      };
      this.voiceWorker = w;
      return w;
    } catch {
      this.voiceWorkerFailed = true;
      return null;
    }
  }

  private voiceRpc(payload: Record<string, unknown>): Promise<Record<string, unknown>> {
    const worker = this.ensureVoiceWorker();
    if (!worker) {
      return Promise.reject(new Error('Voice Web Worker unavailable'));
    }
    const id = this.nextRpcId++;
    return new Promise((resolve, reject) => {
      this.voicePending.set(id, { resolve, reject });
      worker.postMessage({ ...payload, id });
    });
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

  private respawnVoiceWorkerAfterCancel(): void {
    const oldVoice = this.voiceWorker;
    if (oldVoice) {
      try {
        oldVoice.terminate();
      } catch {
        /* ignore */
      }
      this.voiceWorker = null;
    }
    this.setVoiceCrashGuard(null);
    const abortErr = new Error('Download cancelled by user') as Error & { aborted?: boolean };
    abortErr.name = 'AbortError';
    abortErr.aborted = true;
    this.voicePending.forEach((p) => p.reject(abortErr));
    this.voicePending.clear();
    this.llmLoadPromise = null;
    this.loadGen.llm += 1;
    this.llmState = {
      ...this.llmState,
      status: 'not_downloaded',
      progress: 0,
      loadedBytes: 0,
      totalBytes: 0,
      device: 'fallback',
      compileStartedAt: null,
      suggestedSwitchDtype: null,
      error: null,
      activeFile: '',
    };
    this.pushLog(
      'warn',
      'LLM',
      'Cancelled Voice LLM compile — respawned isolated Voice Worker (Ears & Eyes kept live in RAM).',
    );
    this.reconcileStatesFromCacheReport(true);
    this.emit();
    void this.refreshCacheInspection(true);
  }

  private respawnWorkerAfterCancel(cancelledSense: 'ears' | 'eyes' | 'unified'): void {
    const oldWorker = this.worker;
    if (oldWorker) {
      try {
        oldWorker.terminate();
      } catch {
        /* ignore */
      }
      this.worker = null;
    }
    const abortErr = new Error('Download cancelled by user') as Error & { aborted?: boolean };
    abortErr.name = 'AbortError';
    abortErr.aborted = true;
    this.pending.forEach((p) => p.reject(abortErr));
    this.pending.clear();

    const resetLoadedToDisk = (st: OnnxSenseState): OnnxSenseState =>
      st.status === 'ready' ||
      st.status === 'compiling' ||
      st.status === 'loading_cache' ||
      st.status === 'downloading'
        ? {
            ...st,
            status: 'not_downloaded',
            progress: 0,
            loadedBytes: 0,
            totalBytes: 0,
            device: 'fallback',
            compileStartedAt: null,
            suggestedSwitchDtype: null,
            error: null,
            activeFile: '',
          }
        : st;

    this.earsLoadPromise = null;
    this.eyesLoadPromise = null;
    this.unifiedLoadPromise = null;
    this.loadGen.ears += 1;
    this.loadGen.eyes += 1;
    this.loadGen.unified += 1;
    this.earsState = resetLoadedToDisk(this.earsState);
    this.eyesState = resetLoadedToDisk(this.eyesState);
    this.unifiedState = resetLoadedToDisk(this.unifiedState);

    this.pushLog(
      'warn',
      cancelledSense === 'ears' ? 'EARS' : cancelledSense === 'eyes' ? 'EYES' : 'UNIFIED',
      'Cancelled compiling session — respawned Senses Web Worker cleanly (disk cache preserved).',
    );
    this.reconcileStatesFromCacheReport(true);
    this.emit();
    void this.refreshCacheInspection(true);
  }

  public cancelActiveLoad(sense: 'ears' | 'eyes' | 'unified' | 'llm'): void {
    const state =
      sense === 'ears'
        ? this.earsState
        : sense === 'eyes'
          ? this.eyesState
          : sense === 'unified'
            ? this.unifiedState
            : this.llmState;
    const wasStuckCompiling = state.status === 'compiling' || state.status === 'loading_cache';

    this.loadGen[sense] += 1;
    if (sense === 'llm') {
      this.setVoiceCrashGuard(null);
      this.llmLoadPromise = null;
      this.llmState = {
        ...this.llmState,
        status: 'not_downloaded',
        progress: 0,
        loadedBytes: 0,
        totalBytes: 0,
        device: 'fallback',
        compileStartedAt: null,
        suggestedSwitchDtype: null,
        error: null,
        activeFile: '',
      };
      if (wasStuckCompiling && this.voiceWorker) {
        this.respawnVoiceWorkerAfterCancel();
        return;
      }
      if (this.voiceWorker) {
        this.voiceWorker.postMessage({ type: 'cancel_load', sense: 'llm' });
      }
      this.reconcileStatesFromCacheReport(true);
      this.emit();
      void this.refreshCacheInspection(true);
      return;
    }

    if (sense === 'ears') {
      this.earsLoadPromise = null;
      this.earsState = {
        ...this.earsState,
        status: 'not_downloaded',
        progress: 0,
        loadedBytes: 0,
        totalBytes: 0,
        device: 'fallback',
        compileStartedAt: null,
        suggestedSwitchDtype: null,
        error: null,
        activeFile: '',
      };
    } else if (sense === 'eyes') {
      this.eyesLoadPromise = null;
      this.eyesState = {
        ...this.eyesState,
        status: 'not_downloaded',
        progress: 0,
        loadedBytes: 0,
        totalBytes: 0,
        device: 'fallback',
        compileStartedAt: null,
        suggestedSwitchDtype: null,
        error: null,
        activeFile: '',
      };
    } else {
      this.unifiedLoadPromise = null;
      this.unifiedState = {
        ...this.unifiedState,
        status: 'not_downloaded',
        progress: 0,
        loadedBytes: 0,
        totalBytes: 0,
        device: 'fallback',
        compileStartedAt: null,
        suggestedSwitchDtype: null,
        error: null,
        activeFile: '',
      };
    }

    if (wasStuckCompiling && this.worker) {
      this.respawnWorkerAfterCancel(sense);
      return;
    }

    if (this.worker) {
      this.worker.postMessage({ type: 'cancel_load', sense });
    }
    this.reconcileStatesFromCacheReport(true);
    this.emit();
    void this.refreshCacheInspection(true);
  }

  /**
   * Startup auto-loader: inspects real `transformers-cache` (zero network calls)
   * and loads already-cached Unified EmbeddingGemma 2 or classic Ears & Eyes sequentially
   * if `autoLoadCachedSenses` is On.
   */
  public warmUpCachedInBackground(): void {
    if (typeof window === 'undefined') return;
    window.setTimeout(() => {
      void (async () => {
        await this.refreshCacheInspection();
        if (!this.autoLoadCachedSenses) return;
        if (this.sensesMode === 'unified' && this.unifiedState.status === 'cached_on_disk') {
          await this.loadUnifiedSenses();
          return;
        }
        if (this.earsState.status === 'cached_on_disk') {
          await this.loadEars();
        }
        if (this.eyesState.status === 'cached_on_disk') {
          await this.loadEyes();
        }
      })();
    }, 1500);
  }

  public async loadUnifiedSenses(): Promise<boolean> {
    if (this.unifiedState.status === 'ready') return true;
    if (this.unifiedLoadPromise) return this.unifiedLoadPromise;

    const myGen = ++this.loadGen.unified;
    const requestedDtype = coerceUnifiedDtype(this.unifiedState.selectedDtype);
    const run = async (): Promise<boolean> => {
      const fromDisk = this.unifiedState.status === 'cached_on_disk';
      this.sensesMode = 'unified';
      this.unifiedState = {
        ...this.unifiedState,
        status: fromDisk ? 'loading_cache' : 'downloading',
        progress: fromDisk ? 15 : 4,
        loadedBytes: 0,
        totalBytes: 0,
        selectedDtype: requestedDtype,
        dtype: requestedDtype,
        compileStartedAt: null,
        suggestedSwitchDtype: null,
        error: null,
        activeFile: fromDisk
          ? 'Loading EmbeddingGemma 2 from local cache...'
          : 'Downloading EmbeddingGemma 2 (Text + Vision, audio skipped)...',
      };
      this.emit();

      try {
        const res = await this.rpc({
          type: 'load_unified',
          dtype: requestedDtype,
          replaceOlderQuantization: this.replaceOlderQuantization,
          computeBackend: this.computeBackend,
          unifiedBackend: this.unifiedBackend,
        });
        if (myGen !== this.loadGen.unified) return false;

        // RAM Guard: standalone BGE & CLIP were disposed by the worker before loading Unified
        if (this.earsState.status === 'ready') {
          this.earsState = {
            ...this.earsState,
            status: 'not_downloaded',
            progress: 0,
            device: 'fallback',
            loadTimeMs: 0,
            lastLatencyMs: 0,
            error: null,
            activeFile: '',
          };
        }
        if (this.eyesState.status === 'ready') {
          this.eyesState = {
            ...this.eyesState,
            status: 'not_downloaded',
            progress: 0,
            device: 'fallback',
            loadTimeMs: 0,
            lastLatencyMs: 0,
            error: null,
            activeFile: '',
          };
        }

        const resolvedDtype = coerceUnifiedDtype(String(res.dtype ?? requestedDtype));
        this.unifiedState = {
          ...this.unifiedState,
          status: 'ready',
          progress: 100,
          loadedBytes: 0,
          totalBytes: 0,
          device: (res.device as OnnxBackendDevice) ?? 'wasm',
          selectedDtype: resolvedDtype,
          dtype: resolvedDtype,
          approxSizeMb: resolvedDtype === 'q8' ? 520 : 284,
          compileStartedAt: null,
          suggestedSwitchDtype: null,
          loadTimeMs: Number(res.loadTimeMs) || Number(res.latencyMs) || 0,
          lastLatencyMs: Number(res.latencyMs) || 0,
          error: null,
          activeFile: '',
        };
        this.savePrefs({ sensesMode: 'unified', unifiedDtype: resolvedDtype });
        this.reconcileStatesFromCacheReport(true);
        this.emit();
        void this.refreshCacheInspection();

        // Notify listeners so miWorldModel & miCortexRuntime auto-re-embed taught memories & sketches to 768d unified space
        this.onEarsChangedHooks.forEach((fn) => fn());
        this.onEyesChangedHooks.forEach((fn) => fn());
        this.onEarsReadyHooks.forEach((fn) => fn());
        this.onEyesReadyHooks.forEach((fn) => fn());
        return true;
      } catch (err) {
        if (myGen !== this.loadGen.unified) return false;
        const cancelled = this.isCancelledError(err);
        const suggested =
          !cancelled && err && typeof err === 'object' && 'suggestedSwitchDtype' in err
            ? ((err as { suggestedSwitchDtype?: QuantizationDtype | null }).suggestedSwitchDtype ??
              null)
            : null;
        this.unifiedState = {
          ...this.unifiedState,
          status: cancelled ? 'not_downloaded' : 'error',
          progress: 0,
          loadedBytes: 0,
          totalBytes: 0,
          device: 'fallback',
          compileStartedAt: null,
          suggestedSwitchDtype: suggested ? coerceUnifiedDtype(suggested) : null,
          error: cancelled
            ? null
            : err instanceof Error
              ? err.message
              : 'EmbeddingGemma 2 download unavailable offline',
          activeFile: '',
        };
        await this.refreshCacheInspection(cancelled);
        return false;
      } finally {
        if (myGen === this.loadGen.unified) {
          this.unifiedLoadPromise = null;
        }
      }
    };

    this.unifiedLoadPromise = run();
    return this.unifiedLoadPromise;
  }

  public async unloadUnifiedSenses(): Promise<void> {
    if (this.worker) {
      try {
        await this.rpc({ type: 'dispose_unified' });
      } catch {
        /* ignore */
      }
    }
    this.lastCrossModalMatches = [];
    this.unifiedState = {
      ...this.unifiedState,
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

  public async loadEars(): Promise<boolean> {
    if (this.earsState.status === 'ready') return true;
    if (this.earsLoadPromise) return this.earsLoadPromise;

    const myGen = ++this.loadGen.ears;
    const requestedDtype = this.earsState.selectedDtype;
    const run = async (): Promise<boolean> => {
      const fromDisk = this.earsState.status === 'cached_on_disk';
      this.sensesMode = 'classic';
      this.earsState = {
        ...this.earsState,
        status: fromDisk ? 'loading_cache' : 'downloading',
        progress: fromDisk ? 15 : 4,
        loadedBytes: 0,
        totalBytes: 0,
        dtype: requestedDtype,
        compileStartedAt: null,
        suggestedSwitchDtype: null,
        error: null,
        activeFile: fromDisk ? 'Loading from local cache...' : 'Connecting to Hugging Face...',
      };
      this.emit();

      try {
        const res = await this.rpc({
          type: 'load_ears',
          earsVariant: this.earsVariant,
          dtype: requestedDtype,
          replaceOlderQuantization: this.replaceOlderQuantization,
          computeBackend: this.computeBackend,
        });
        if (myGen !== this.loadGen.ears) return false;
        if (this.unifiedState.status === 'ready') {
          this.lastCrossModalMatches = [];
          this.unifiedState = {
            ...this.unifiedState,
            status: 'not_downloaded',
            progress: 0,
            device: 'fallback',
            loadTimeMs: 0,
            lastLatencyMs: 0,
            error: null,
            activeFile: '',
          };
        }
        this.earsState = {
          ...this.earsState,
          status: 'ready',
          progress: 100,
          loadedBytes: 0,
          totalBytes: 0,
          device: (res.device as OnnxBackendDevice) ?? 'wasm',
          dtype: String(res.dtype ?? requestedDtype),
          compileStartedAt: null,
          suggestedSwitchDtype: null,
          loadTimeMs: Number(res.loadTimeMs) || Number(res.latencyMs) || 0,
          lastLatencyMs: Number(res.latencyMs) || 0,
          error: null,
          activeFile: '',
        };
        this.savePrefs({ sensesMode: 'classic', earsCached: true, earsDtype: requestedDtype });
        this.reconcileStatesFromCacheReport(true);
        this.emit();
        void this.refreshCacheInspection();
        this.onEarsReadyHooks.forEach((fn) => fn());
        return true;
      } catch (err) {
        if (myGen !== this.loadGen.ears) return false;
        const cancelled = this.isCancelledError(err);
        const suggested =
          !cancelled && err && typeof err === 'object' && 'suggestedSwitchDtype' in err
            ? ((err as { suggestedSwitchDtype?: QuantizationDtype | null }).suggestedSwitchDtype ??
              null)
            : null;
        this.earsState = {
          ...this.earsState,
          status: cancelled ? 'not_downloaded' : 'error',
          progress: 0,
          loadedBytes: 0,
          totalBytes: 0,
          device: 'fallback',
          compileStartedAt: null,
          suggestedSwitchDtype: suggested,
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
        if (myGen === this.loadGen.ears) {
          this.earsLoadPromise = null;
        }
      }
    };

    this.earsLoadPromise = run();
    return this.earsLoadPromise;
  }

  public async loadEyes(): Promise<boolean> {
    if (this.eyesState.status === 'ready') return true;
    if (this.eyesLoadPromise) return this.eyesLoadPromise;

    const myGen = ++this.loadGen.eyes;
    const requestedDtype = this.eyesState.selectedDtype;
    const run = async (): Promise<boolean> => {
      const fromDisk = this.eyesState.status === 'cached_on_disk';
      this.sensesMode = 'classic';
      this.eyesState = {
        ...this.eyesState,
        status: fromDisk ? 'loading_cache' : 'downloading',
        progress: fromDisk ? 15 : 4,
        loadedBytes: 0,
        totalBytes: 0,
        dtype: requestedDtype,
        compileStartedAt: null,
        suggestedSwitchDtype: null,
        error: null,
        activeFile: fromDisk ? 'Loading from local cache...' : 'Connecting to Hugging Face...',
      };
      this.emit();

      try {
        const res = await this.rpc({
          type: 'load_eyes',
          eyesVariant: this.eyesVariant,
          dtype: requestedDtype,
          replaceOlderQuantization: this.replaceOlderQuantization,
          computeBackend: this.computeBackend,
        });
        if (myGen !== this.loadGen.eyes) return false;
        if (this.unifiedState.status === 'ready') {
          this.lastCrossModalMatches = [];
          this.unifiedState = {
            ...this.unifiedState,
            status: 'not_downloaded',
            progress: 0,
            device: 'fallback',
            loadTimeMs: 0,
            lastLatencyMs: 0,
            error: null,
            activeFile: '',
          };
        }
        this.eyesState = {
          ...this.eyesState,
          status: 'ready',
          progress: 100,
          loadedBytes: 0,
          totalBytes: 0,
          device: (res.device as OnnxBackendDevice) ?? 'wasm',
          dtype: String(res.dtype ?? requestedDtype),
          compileStartedAt: null,
          suggestedSwitchDtype: null,
          loadTimeMs: Number(res.loadTimeMs) || Number(res.latencyMs) || 0,
          lastLatencyMs: Number(res.latencyMs) || 0,
          error: null,
          activeFile: '',
        };
        this.savePrefs({ sensesMode: 'classic', eyesCached: true, eyesDtype: requestedDtype });
        this.reconcileStatesFromCacheReport(true);
        this.emit();
        this.onEyesReadyHooks.forEach((fn) => fn());
        void this.refreshCacheInspection();
        return true;
      } catch (err) {
        if (myGen !== this.loadGen.eyes) return false;
        const cancelled = this.isCancelledError(err);
        const suggested =
          !cancelled && err && typeof err === 'object' && 'suggestedSwitchDtype' in err
            ? ((err as { suggestedSwitchDtype?: QuantizationDtype | null }).suggestedSwitchDtype ??
              null)
            : null;
        this.eyesState = {
          ...this.eyesState,
          status: cancelled ? 'not_downloaded' : 'error',
          progress: 0,
          loadedBytes: 0,
          totalBytes: 0,
          device: 'fallback',
          compileStartedAt: null,
          suggestedSwitchDtype: suggested,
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
        if (myGen === this.loadGen.eyes) {
          this.eyesLoadPromise = null;
        }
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

    const myGen = ++this.loadGen.llm;
    const requestedDtype = this.llmState.selectedDtype;
    const run = async (): Promise<boolean> => {
      const fromDisk = this.llmState.status === 'cached_on_disk';
      this.llmState = {
        ...this.llmState,
        status: fromDisk ? 'loading_cache' : 'downloading',
        progress: fromDisk ? 15 : 4,
        loadedBytes: 0,
        totalBytes: 0,
        dtype: requestedDtype,
        compileStartedAt: null,
        suggestedSwitchDtype: null,
        error: null,
        activeFile: fromDisk ? 'Loading from local cache...' : 'Connecting to Hugging Face...',
      };
      this.emit();

      this.setVoiceCrashGuard(this.llmState.modelId || target);
      try {
        const res = await this.voiceRpc({
          type: 'load_llm',
          llmModel: target,
          dtype: requestedDtype,
          replaceOlderQuantization: this.replaceOlderQuantization,
          computeBackend: this.computeBackend,
        });
        this.setVoiceCrashGuard(null);
        if (myGen !== this.loadGen.llm) return false;
        this.llmState = {
          ...this.llmState,
          status: 'ready',
          progress: 100,
          loadedBytes: 0,
          totalBytes: 0,
          device: (res.device as OnnxBackendDevice) ?? 'wasm',
          dtype: String(res.dtype ?? requestedDtype),
          compileStartedAt: null,
          suggestedSwitchDtype: null,
          loadTimeMs: Number(res.loadTimeMs) || Number(res.latencyMs) || 0,
          lastLatencyMs: Number(res.latencyMs) || 0,
          error: null,
          activeFile: '',
        };
        this.savePrefs({ llmDtype: requestedDtype });
        this.emit();
        void this.refreshCacheInspection();
        return true;
      } catch (err) {
        this.setVoiceCrashGuard(null);
        if (myGen !== this.loadGen.llm) return false;
        const cancelled = this.isCancelledError(err);
        const suggested =
          !cancelled && err && typeof err === 'object' && 'suggestedSwitchDtype' in err
            ? ((err as { suggestedSwitchDtype?: QuantizationDtype | null }).suggestedSwitchDtype ??
              null)
            : null;
        this.llmState = {
          ...this.llmState,
          status: cancelled ? 'not_downloaded' : 'error',
          progress: 0,
          loadedBytes: 0,
          totalBytes: 0,
          device: 'fallback',
          compileStartedAt: null,
          suggestedSwitchDtype: suggested,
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
        this.setVoiceCrashGuard(null);
        if (myGen === this.loadGen.llm) {
          this.llmLoadPromise = null;
        }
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
    if (this.voiceWorker) {
      try {
        await this.voiceRpc({ type: 'unload_llm' });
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
    if (this.voiceWorker && this.llmState.modelId === modelId) {
      try {
        await this.voiceRpc({ type: 'unload_llm' });
      } catch {
        /* ignore */
      }
    }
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
    if (this.unifiedState.modelId === modelId) {
      this.lastCrossModalMatches = [];
      this.unifiedState = {
        ...this.unifiedState,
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
   * Deletes ONLY a single cached quantization (`dtype`) of `modelId` from `transformers-cache`.
   */
  public async deleteCachedModelDtype(
    modelId: string,
    dtype: string,
  ): Promise<{ deletedCount: number; freedBytes: number }> {
    let result = { deletedCount: 0, freedBytes: 0 };
    if (this.voiceWorker && this.llmState.modelId === modelId && this.llmState.dtype === dtype) {
      try {
        await this.voiceRpc({ type: 'unload_llm' });
      } catch {
        /* ignore */
      }
    }
    if (this.worker && isQuantizationDtype(dtype)) {
      try {
        const res = await this.rpc({ type: 'delete_model_dtype', modelId, dtype });
        if (res.deleted && typeof res.deleted === 'object') {
          result = res.deleted as { deletedCount: number; freedBytes: number };
        }
        if (res.cacheReport && typeof res.cacheReport === 'object') {
          this.cacheReport = res.cacheReport as TransformersCacheReport;
        }
      } catch {
        result = await deleteSingleQuantizationFromCache(modelId, dtype);
      }
    } else {
      result = await deleteSingleQuantizationFromCache(modelId, dtype);
      this.pushLog(
        'info',
        'CACHE',
        `Deleted ${dtype} weights for "${modelId}" (${result.deletedCount} files, ${(result.freedBytes / (1024 * 1024)).toFixed(1)} MB freed).`,
      );
    }

    if (this.earsState.modelId === modelId && this.earsState.dtype === dtype) {
      this.earsState = {
        ...this.earsState,
        status: 'not_downloaded',
        progress: 0,
        device: 'fallback',
        error: null,
      };
    }
    if (this.eyesState.modelId === modelId && this.eyesState.dtype === dtype) {
      this.eyesState = {
        ...this.eyesState,
        status: 'not_downloaded',
        progress: 0,
        device: 'fallback',
        error: null,
      };
    }
    if (this.unifiedState.modelId === modelId && this.unifiedState.dtype === dtype) {
      this.lastCrossModalMatches = [];
      this.unifiedState = {
        ...this.unifiedState,
        status: 'not_downloaded',
        progress: 0,
        device: 'fallback',
        error: null,
      };
    }
    if (this.llmState.modelId === modelId && this.llmState.dtype === dtype) {
      this.llmState = {
        ...this.llmState,
        status: 'not_downloaded',
        progress: 0,
        device: 'fallback',
        error: null,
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
    if (this.voiceWorker) {
      try {
        await this.voiceRpc({ type: 'unload_llm' });
      } catch {
        /* ignore */
      }
    }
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
    this.lastCrossModalMatches = [];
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
    this.unifiedState = {
      ...this.unifiedState,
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

  public async embedText(
    text: string,
    opts?: { purpose?: UnifiedTextPurpose; title?: string },
  ): Promise<{
    vector: Float32Array;
    backend: 'onnx' | 'fallback';
    latencyMs: number;
  }> {
    const t0 = performance.now();
    if (miNativeSenses.isReady()) {
      const nativeRes = await miNativeSenses.embedText(
        text,
        opts?.purpose ?? 'query',
        opts?.title ?? null,
      );
      if (nativeRes) {
        return { vector: nativeRes.vector, backend: 'onnx', latencyMs: nativeRes.latencyMs };
      }
    }
    if (this.unifiedState.status === 'ready') {
      try {
        const res = await this.rpc({
          type: 'embed_text',
          text,
          useUnified: true,
          textPurpose: opts?.purpose ?? 'query',
          textTitle: opts?.title ?? null,
          dtype: this.unifiedState.selectedDtype,
          computeBackend: this.computeBackend,
          unifiedBackend: this.unifiedBackend,
        });
        const vec = res.vector as Float32Array;
        const ms = Number(res.latencyMs) || Math.max(1, Math.round(performance.now() - t0));
        this.unifiedState = {
          ...this.unifiedState,
          device: (res.device as OnnxBackendDevice) ?? this.unifiedState.device,
          dtype: String(res.dtype ?? this.unifiedState.selectedDtype),
          lastLatencyMs: ms,
        };
        this.emit();
        return { vector: vec, backend: 'onnx', latencyMs: ms };
      } catch {
        // Fallback smoothly
      }
    }
    if (this.earsState.status === 'ready') {
      try {
        const res = await this.rpc({
          type: 'embed_text',
          text,
          earsVariant: this.earsVariant,
          dtype: this.earsState.selectedDtype,
          computeBackend: this.computeBackend,
        });
        const vec = res.vector as Float32Array;
        const ms = Number(res.latencyMs) || Math.max(1, Math.round(performance.now() - t0));
        this.earsState = {
          ...this.earsState,
          device: (res.device as OnnxBackendDevice) ?? this.earsState.device,
          dtype: String(res.dtype ?? this.earsState.selectedDtype),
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
    if (rgba224 && miNativeSenses.isReady()) {
      const nativeRes = await miNativeSenses.embedImage(rgba224);
      if (nativeRes) {
        return {
          vector: nativeRes.vector,
          backend: 'onnx',
          latencyMs: nativeRes.latencyMs,
          encoderId: NATIVE_SENSES_ENCODER_ID,
        };
      }
    }
    if (rgba224 && this.unifiedState.status === 'ready') {
      try {
        const copy = new Uint8ClampedArray(rgba224);
        const res = await this.rpc(
          {
            type: 'embed_image',
            rgba: copy,
            width: 224,
            height: 224,
            useUnified: true,
            dtype: this.unifiedState.selectedDtype,
            computeBackend: this.computeBackend,
            unifiedBackend: this.unifiedBackend,
          },
          [copy.buffer],
        );
        const vec = res.vector as Float32Array;
        const ms = Number(res.latencyMs) || Math.max(1, Math.round(performance.now() - t0));
        this.unifiedState = {
          ...this.unifiedState,
          device: (res.device as OnnxBackendDevice) ?? this.unifiedState.device,
          dtype: String(res.dtype ?? this.unifiedState.selectedDtype),
          lastLatencyMs: ms,
        };
        this.emit();
        return {
          vector: vec,
          backend: 'onnx',
          latencyMs: ms,
          encoderId: this.unifiedState.modelId,
        };
      } catch {
        // Fallback smoothly
      }
    }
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
            dtype: this.eyesState.selectedDtype,
            computeBackend: this.computeBackend,
          },
          [copy.buffer],
        );
        const vec = res.vector as Float32Array;
        const ms = Number(res.latencyMs) || Math.max(1, Math.round(performance.now() - t0));
        this.eyesState = {
          ...this.eyesState,
          device: (res.device as OnnxBackendDevice) ?? this.eyesState.device,
          dtype: String(res.dtype ?? this.eyesState.selectedDtype),
          lastLatencyMs: ms,
        };
        this.emit();
        return { vector: vec, backend: 'onnx', latencyMs: ms, encoderId: this.eyesState.modelId };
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
    if (rgba224 && miNativeSenses.isReady() && labels.length > 0) {
      const nativeRes = await miNativeSenses.scoreImageAgainstLabels(rgba224, labels);
      if (nativeRes) {
        return {
          vector: nativeRes.vector,
          scores: nativeRes.scores,
          backend: 'onnx',
          device: 'wasm',
          latencyMs: nativeRes.latencyMs,
        };
      }
    }
    if (rgba224 && this.unifiedState.status === 'ready' && labels.length > 0) {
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
            useUnified: true,
            dtype: this.unifiedState.selectedDtype,
            computeBackend: this.computeBackend,
            unifiedBackend: this.unifiedBackend,
          },
          [copy.buffer],
        );
        const vec = res.vector as Float32Array;
        const scores = Array.isArray(res.scores)
          ? (res.scores as Array<{ label: string; score: number }>)
          : [];
        const ms = Number(res.latencyMs) || Math.max(1, Math.round(performance.now() - t0));
        const dev = (res.device as OnnxBackendDevice) ?? this.unifiedState.device;
        this.unifiedState = {
          ...this.unifiedState,
          device: dev,
          dtype: String(res.dtype ?? this.unifiedState.selectedDtype),
          lastLatencyMs: ms,
        };
        this.emit();
        return { vector: vec, scores, backend: 'onnx', device: dev, latencyMs: ms };
      } catch {
        // Fallback smoothly
      }
    }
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
            dtype: this.eyesState.selectedDtype,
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
          dtype: String(res.dtype ?? this.eyesState.selectedDtype),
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

  public getActiveLlmShortLabel(): string {
    const opt = LOCAL_LLM_OPTIONS.find((o) => o.id === this.localLlmModel);
    return opt?.shortLabel ?? 'Neural';
  }

  public async generateLocalLlmReply(
    promptOrCompact: string | (CompactVoicePromptInput & { maxNewTokens?: number }),
    userPrompt?: string,
    maxNewTokens = 28,
  ): Promise<{
    text: string;
    rawText: string;
    tokenCount: number;
    latencyMs: number;
    tokensPerSec: number | null;
    model: string;
    modelLabel: string;
  } | null> {
    if (!this.isLlmReady() || this.localLlmModel === 'none') return null;
    try {
      const payload: Record<string, unknown> = {
        type: 'generate_llm',
        llmModel: this.localLlmModel,
        dtype: this.llmState.selectedDtype,
        computeBackend: this.computeBackend,
      };
      if (typeof promptOrCompact === 'string') {
        payload.systemPrompt = promptOrCompact;
        payload.userPrompt = userPrompt ?? '';
        payload.maxNewTokens = maxNewTokens;
        payload.mode = 'inspect';
      } else {
        payload.messages = buildCompactVoiceMessages(promptOrCompact);
        payload.mode = promptOrCompact.mode ?? 'inspect';
        payload.maxNewTokens =
          promptOrCompact.maxNewTokens ?? (payload.mode === 'chat' ? 32 : 28);
      }

      const res = await this.voiceRpc(payload);
      const rawText = String(res.rawText ?? res.text ?? '').trim();
      const text = cleanOfflineLlmSpeech(String(res.text ?? rawText));
      const ms = Number(res.latencyMs) || 1;
      const tps = typeof res.tokensPerSec === 'number' ? res.tokensPerSec : null;
      const tokenCount = Number(res.tokenCount) || Math.max(1, estimateTokenCount(text || rawText));
      const modelLabel = this.getActiveLlmShortLabel();
      this.llmState = {
        ...this.llmState,
        device: (res.device as OnnxBackendDevice) ?? this.llmState.device,
        dtype: String(res.dtype ?? this.llmState.selectedDtype),
        lastLatencyMs: ms,
        lastTokensPerSec: tps,
      };
      this.emit();
      return {
        text,
        rawText,
        tokenCount,
        latencyMs: ms,
        tokensPerSec: tps,
        model: this.localLlmModel,
        modelLabel,
      };
    } catch {
      return null;
    }
  }

  /**
   * Runs single-pass JSON-schema-constrained cognition in the isolated Web Preview Voice Worker
   * using `@huggingface/transformers-structured-output`. Returns `null` if parsing fails so the
   * caller can seamlessly fall back to plain grounded text generation.
   */
  public async generateStructuredCognitiveReply(
    input: CognitivePromptInput & { maxNewTokens?: number },
  ): Promise<{
    packet: CognitivePacket;
    rawText: string;
    tokenCount: number;
    latencyMs: number;
    tokensPerSec: number | null;
    modelLabel: string;
    structuredUsed: boolean;
  } | null> {
    if (!this.isLlmReady() || this.localLlmModel === 'none') return null;
    try {
      const res = await this.voiceRpc({
        type: 'generate_llm',
        llmModel: this.localLlmModel,
        dtype: this.llmState.selectedDtype,
        computeBackend: this.computeBackend,
        messages: buildCognitiveMessages(input),
        mode: input.mode ?? 'chat',
        maxNewTokens: input.maxNewTokens ?? 112,
        structuredCognitive: true,
      });
      const rawText = String(res.rawText ?? res.text ?? '').trim();
      const ms = Number(res.latencyMs) || 1;
      const tps = typeof res.tokensPerSec === 'number' ? res.tokensPerSec : null;
      const tokenCount = Number(res.tokenCount) || Math.max(1, estimateTokenCount(rawText));
      const modelLabel = this.getActiveLlmShortLabel();
      this.llmState = {
        ...this.llmState,
        device: (res.device as OnnxBackendDevice) ?? this.llmState.device,
        dtype: String(res.dtype ?? this.llmState.selectedDtype),
        lastLatencyMs: ms,
        lastTokensPerSec: tps,
      };
      this.emit();

      const packet = parseCognitiveJsonPacket(rawText);
      if (!packet) return null;

      return {
        packet,
        rawText,
        tokenCount,
        latencyMs: ms,
        tokensPerSec: tps,
        modelLabel,
        structuredUsed: Boolean(res.structuredUsed),
      };
    } catch {
      return null;
    }
  }
}

export const onnxSenses = new OnnxSensesManager();
