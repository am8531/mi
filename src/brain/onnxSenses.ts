/**
 * Native Senses Facade & Local 9.48M Fallback Embeddings (`onnxSenses.ts`)
 * ------------------------------------------------------------------------
 * 100% Native `llama.cpp` Engine + Instant Local JS Fallback (ZERO WebView ONNX / WASM / Workers).
 *
 * - Inside Android APK when Slot 2 (`127.0.0.1:18082`) is active:
 *   routes `embedText`, `embedImage`, and `scoreClipSketch` straight to native `miNativeSenses`
 *   (`EmbeddingGemma 2` Q8_0 + Vision `mmproj`, `--parallel 2`).
 * - Inside Web Preview (or whenever Slot 2 is off):
 *   returns deterministic local JS embeddings instantaneously for Mi's ~9.48M 4-tier neural brain
 *   while recording smooth Ears & Eyes telemetry pulses for `Brain Flow`.
 */

import { miMindStream } from './miMindStream';
import { miNativeLlm } from './miNativeLlm';
import { miNativeModelTransfer } from './miNativeModelTransfer';
import { miNativeSenses, NATIVE_SENSES_ENCODER_ID } from './miNativeSenses';
import {
  UNIFIED_EMBED_DIM,
  type CrossModalMatchResult,
  type UnifiedTextPurpose,
} from './unifiedSensesUtils';
import { cleanOfflineLlmSpeech } from './voicePromptAndParser';

export { cleanOfflineLlmSpeech, UNIFIED_EMBED_DIM };
export type CrossModalMemoryMatch = CrossModalMatchResult;

export const EARS_EMBED_DIM = 1024;
export const EYES_EMBED_DIM = 768;
export const UNIFIED_EMBEDDING_MODEL_ID = NATIVE_SENSES_ENCODER_ID;

export type ComputeBackendPref =
  | 'auto'
  | 'webgpu'
  | 'experimental_webnn'
  | 'webnn_npu'
  | 'webnn_gpu'
  | 'wasm';

export type OnnxRuntimeBackend = 'webgpu' | 'webnn-npu' | 'webnn-gpu' | 'wasm';
export type OnnxBackendDevice = OnnxRuntimeBackend | 'native' | 'fallback';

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
  category: 'HW' | 'CACHE' | 'EARS' | 'EYES' | 'UNIFIED' | 'LLM' | 'MEM';
  message: string;
}

export type OnnxSenseStatus = 'idle' | 'ready' | 'error';

export interface OnnxSenseState {
  status: OnnxSenseStatus;
  modelId: string;
  device: OnnxBackendDevice;
  lastLatencyMs: number;
  error: string | null;
}

export interface OnnxSensesSnapshot {
  activeBackend: OnnxBackendDevice;
  gpuAdapterName: string | null;
  estimatedLoadedRamMb: number;
  unified: OnnxSenseState;
  ears: OnnxSenseState;
  eyes: OnnxSenseState;
  llm: OnnxSenseState;
  lastCrossModalMatches: CrossModalMemoryMatch[];
  runtimeLogs: RuntimeLogEntry[];
  verboseDiagnostics: boolean;
}

export interface ClipSketchScoreResult {
  vector: Float32Array;
  scores: Array<{ label: string; score: number }>;
  usedClip: boolean;
  device: OnnxBackendDevice;
  latencyMs: number;
}

const MAX_RUNTIME_LOGS = 400;
const VERBOSE_LOG_STORAGE_KEY = 'mi_verbose_logs_v1';

function readInitialVerboseLogs(): boolean {
  try {
    if (typeof window !== 'undefined' && typeof window.localStorage !== 'undefined') {
      const saved = window.localStorage.getItem(VERBOSE_LOG_STORAGE_KEY);
      if (saved === '0' || saved === 'false') return false;
      if (saved === '1' || saved === 'true') return true;
    }
  } catch {
    // ignore storage errors
  }
  return true;
}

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
    case 'native':
      return 'Native C++ llama.cpp';
    case 'webgpu':
      return 'WebGPU';
    case 'webnn-npu':
      return 'WebNN-NPU';
    case 'webnn-gpu':
      return 'WebNN-GPU';
    case 'wasm':
      return 'WASM CPU';
    default:
      return 'Local 9.48M JS';
  }
}

export function formatRuntimeLogLine(entry: RuntimeLogEntry): string {
  const d = new Date(entry.ts);
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  const ss = String(d.getSeconds()).padStart(2, '0');
  const ms = String(d.getMilliseconds()).padStart(3, '0');
  return `[${hh}:${mm}:${ss}.${ms}] [${entry.level.toUpperCase()}] [${entry.category}] ${entry.message}`;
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

class NativeSensesFacade {
  private listeners = new Set<() => void>();
  private runtimeLogs: RuntimeLogEntry[] = [];
  private logSeq = 1;
  private verboseDiagnostics = readInitialVerboseLogs();
  private lastCrossModalMatches: CrossModalMemoryMatch[] = [];
  private snapshotCache: OnnxSensesSnapshot | null = null;

  private earsReadyCallbacks = new Set<() => void>();
  private eyesReadyCallbacks = new Set<() => void>();

  constructor() {
    miNativeLlm.setLogSink((level, category, message) => {
      this.pushLog(level, category, message);
    });
    miNativeSenses.setLogSink((level, category, message) => {
      this.pushLog(level, category, message);
    });
    miNativeModelTransfer.setLogSink((level, category, message) => {
      this.pushLog(level, category, message);
    });
    miNativeSenses.onStatusChange((ready) => {
      if (ready) {
        this.earsReadyCallbacks.forEach((cb) => cb());
        this.eyesReadyCallbacks.forEach((cb) => cb());
      }
      this.emit();
    });
    miNativeSenses.subscribe(() => this.emit());
    miNativeLlm.subscribe(() => this.emit());
  }

  public onEarsReady(cb: () => void): () => void {
    this.earsReadyCallbacks.add(cb);
    return () => {
      this.earsReadyCallbacks.delete(cb);
    };
  }

  public onEarsChanged(cb: () => void): () => void {
    return this.onEarsReady(cb);
  }

  public onEyesReady(cb: () => void): () => void {
    this.eyesReadyCallbacks.add(cb);
    return () => {
      this.eyesReadyCallbacks.delete(cb);
    };
  }

  public onEyesChanged(cb: () => void): () => void {
    return this.onEyesReady(cb);
  }

  public subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(): void {
    const sensesReady = miNativeSenses.isReady();
    const sensesSnap = miNativeSenses.getSnapshot();
    const llmReady = miNativeLlm.isReady();
    const llmSnap = miNativeLlm.getSnapshot();
    const activeBackend: OnnxBackendDevice = sensesReady || llmReady ? 'native' : 'fallback';
    const estimatedLoadedRamMb =
      38 + (sensesReady ? 420 : 0) + (llmReady ? 1100 : 0);

    this.snapshotCache = {
      activeBackend,
      gpuAdapterName: null,
      estimatedLoadedRamMb,
      unified: {
        status: sensesReady ? 'ready' : sensesSnap.status === 'error' ? 'error' : 'idle',
        modelId: NATIVE_SENSES_ENCODER_ID,
        device: sensesReady ? 'native' : 'fallback',
        lastLatencyMs: sensesSnap.lastLatencyMs,
        error: sensesSnap.lastError,
      },
      ears: {
        status: sensesReady ? 'ready' : 'idle',
        modelId: sensesReady ? NATIVE_SENSES_ENCODER_ID : 'local-9.48m-js',
        device: sensesReady ? 'native' : 'fallback',
        lastLatencyMs: sensesSnap.earsLatencyMs,
        error: null,
      },
      eyes: {
        status: sensesReady ? 'ready' : 'idle',
        modelId: sensesReady ? NATIVE_SENSES_ENCODER_ID : 'local-9.48m-js',
        device: sensesReady ? 'native' : 'fallback',
        lastLatencyMs: sensesSnap.eyesLatencyMs,
        error: null,
      },
      llm: {
        status: llmReady ? 'ready' : llmSnap.lastError ? 'error' : 'idle',
        modelId: llmSnap.activeModelLabel ?? 'local-9.48m-js',
        device: llmReady ? 'native' : 'fallback',
        lastLatencyMs: llmSnap.lastLatencyMs,
        error: llmSnap.lastError,
      },
      lastCrossModalMatches: this.lastCrossModalMatches,
      runtimeLogs: this.runtimeLogs,
      verboseDiagnostics: this.verboseDiagnostics,
    };
    this.listeners.forEach((fn) => fn());
  }

  public getSnapshot(): OnnxSensesSnapshot {
    if (!this.snapshotCache) this.emit();
    return this.snapshotCache!;
  }

  public isVerboseDiagnostics(): boolean {
    return this.verboseDiagnostics;
  }

  public setVerboseDiagnostics(enabled: boolean): void {
    this.verboseDiagnostics = Boolean(enabled);
    try {
      if (typeof window !== 'undefined' && typeof window.localStorage !== 'undefined') {
        window.localStorage.setItem(VERBOSE_LOG_STORAGE_KEY, this.verboseDiagnostics ? '1' : '0');
      }
    } catch {
      // ignore storage errors
    }
    this.pushLog(
      'info',
      'HW',
      `[LOG] Verbose diagnostics ${this.verboseDiagnostics ? 'ENABLED (full prompts, embeddings, guards, scores)' : 'DISABLED (compact mode)'}.`,
    );
  }

  public logTrace(
    category: RuntimeLogEntry['category'],
    message: string,
    level: RuntimeLogEntry['level'] = 'info',
  ): void {
    if (!this.verboseDiagnostics) return;
    this.pushLog(level, category, message);
  }

  public pushLog(
    level: RuntimeLogEntry['level'],
    category: RuntimeLogEntry['category'],
    message: string,
  ): void {
    const safeMsg = message.length > 4000 ? `${message.slice(0, 3997)}...` : message;
    const entry: RuntimeLogEntry = {
      id: this.logSeq++,
      ts: Date.now(),
      level,
      category,
      message: safeMsg,
    };
    this.runtimeLogs = [...this.runtimeLogs.slice(-(MAX_RUNTIME_LOGS - 1)), entry];
    this.emit();
  }

  public clearRuntimeLogs(): void {
    this.runtimeLogs = [];
    this.emit();
  }

  public formatRuntimeLogsForCopy(): string {
    return this.runtimeLogs.map(formatRuntimeLogLine).join('\n');
  }

  public logMemoryEvent(message: string): void {
    this.pushLog('info', 'MEM', message);
  }

  public logVoiceFact(fact: string): void {
    this.pushLog('info', 'LLM', `Fact (${fact.length}ch): ${this.verboseDiagnostics ? fact : fact.slice(0, 140)}`);
  }

  public logVoiceRaw(modelLabel: string, raw: string): void {
    const display = this.verboseDiagnostics ? raw.replace(/\r\n?/g, '\n') : raw.slice(0, 160);
    this.pushLog('info', 'LLM', `${modelLabel} raw (${raw.length}ch): ${display}`);
  }

  public logVoiceGuardRejection(raw: string): void {
    this.pushLog(
      'warn',
      'LLM',
      `Voice guard rejected ungrounded reply: ${this.verboseDiagnostics ? raw : raw.slice(0, 120)}`,
    );
  }

  public logVoiceReply(modelLabel: string, tokenCount: number, contextTag: string): void {
    this.pushLog('ok', 'LLM', `${modelLabel} reply (${tokenCount} tok · ${contextTag})`);
  }

  public isUnifiedReady(): boolean {
    return miNativeSenses.isReady();
  }

  public isEarsReady(): boolean {
    return miNativeSenses.isReady();
  }

  public isEyesReady(): boolean {
    return miNativeSenses.isReady();
  }

  public isLlmReady(): boolean {
    return miNativeLlm.isReady();
  }

  public isAnyModelBusy(): boolean {
    return miNativeSenses.isBusy() || miNativeLlm.isBusy();
  }

  public getActiveEarsEncoderId(): string {
    return miNativeSenses.isReady() ? NATIVE_SENSES_ENCODER_ID : 'local-9.48m-js';
  }

  public getActiveEyesEncoderId(): string {
    return miNativeSenses.isReady() ? NATIVE_SENSES_ENCODER_ID : 'local-9.48m-js';
  }

  public setLastCrossModalMatches(matches: CrossModalMemoryMatch[]): void {
    this.lastCrossModalMatches = matches.slice(0, 4);
    this.emit();
  }

  /** No-op: WebView ONNX cache warming has been completely removed in favor of 100% Native llama.cpp. */
  public warmUpCachedInBackground(): void {
    // Intentionally empty — native GGUF models are started explicitly via MiLlamaServer.
  }

  public async embedText(
    text: string,
    opts?: { purpose?: UnifiedTextPurpose; title?: string | null },
  ): Promise<{
    vector: Float32Array;
    backend: 'onnx' | 'fallback';
    usedOnnx: boolean;
    device: OnnxBackendDevice;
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
        const adapted = adaptEmbeddingDimension(nativeRes.vector, EARS_EMBED_DIM);
        miMindStream.recordEmbeddingVector(adapted, 'ears');
        miMindStream.pulseInput('ears');
        return {
          vector: adapted,
          backend: 'onnx',
          usedOnnx: true,
          device: 'native',
          latencyMs: nativeRes.latencyMs,
        };
      }
    }
    const fallbackVec = computeFallbackTextEmbedding(text);
    const latencyMs = Math.max(1, Math.round(performance.now() - t0));
    miNativeSenses.recordLanePulse('ears', latencyMs);
    miMindStream.recordEmbeddingVector(fallbackVec, 'ears');
    miMindStream.pulseInput('ears');
    return {
      vector: fallbackVec,
      backend: 'fallback',
      usedOnnx: false,
      device: 'fallback',
      latencyMs,
    };
  }

  public async embedImage(
    rgba224: Uint8ClampedArray | null,
    grid20x20: Float32Array,
    geom8: Float32Array,
  ): Promise<{
    vector: Float32Array;
    backend: 'onnx' | 'fallback';
    usedOnnx: boolean;
    device: OnnxBackendDevice;
    latencyMs: number;
  }> {
    const t0 = performance.now();
    if (rgba224 && miNativeSenses.isReady()) {
      const nativeRes = await miNativeSenses.embedImage(rgba224);
      if (nativeRes) {
        const adapted = adaptEmbeddingDimension(nativeRes.vector, EYES_EMBED_DIM);
        miMindStream.recordEmbeddingVector(adapted, 'eyes');
        miMindStream.pulseInput('eyes');
        return {
          vector: adapted,
          backend: 'onnx',
          usedOnnx: true,
          device: 'native',
          latencyMs: nativeRes.latencyMs,
        };
      }
    }
    const fallbackVec = computeFallbackImageEmbedding(grid20x20, geom8);
    const latencyMs = Math.max(1, Math.round(performance.now() - t0));
    miNativeSenses.recordLanePulse('eyes', latencyMs);
    miMindStream.recordEmbeddingVector(fallbackVec, 'eyes');
    miMindStream.pulseInput('eyes');
    return {
      vector: fallbackVec,
      backend: 'fallback',
      usedOnnx: false,
      device: 'fallback',
      latencyMs,
    };
  }

  public async scoreClipSketch(
    rgba224: Uint8ClampedArray | null,
    candidateLabels: ReadonlyArray<string>,
    grid20x20: Float32Array,
    geom8: Float32Array,
    _mode: 'sketch' | 'world_scene' = 'sketch',
  ): Promise<ClipSketchScoreResult> {
    const t0 = performance.now();
    if (rgba224 && miNativeSenses.isReady() && candidateLabels.length > 0) {
      const nativeRes = await miNativeSenses.scoreImageAgainstLabels(rgba224, candidateLabels);
      if (nativeRes) {
        const adapted = adaptEmbeddingDimension(nativeRes.vector, EYES_EMBED_DIM);
        miMindStream.recordEmbeddingVector(adapted, 'eyes');
        miMindStream.pulseInput('eyes');
        return {
          vector: adapted,
          scores: nativeRes.scores,
          usedClip: true,
          device: 'native',
          latencyMs: nativeRes.latencyMs,
        };
      }
    }

    const fallbackVec = computeFallbackImageEmbedding(grid20x20, geom8);
    const latencyMs = Math.max(1, Math.round(performance.now() - t0));
    miNativeSenses.recordLanePulse('eyes', latencyMs);
    miMindStream.recordEmbeddingVector(fallbackVec, 'eyes');
    miMindStream.pulseInput('eyes');
    return {
      vector: fallbackVec,
      scores: [],
      usedClip: false,
      device: 'fallback',
      latencyMs,
    };
  }
}

export const onnxSenses = new NativeSensesFacade();
