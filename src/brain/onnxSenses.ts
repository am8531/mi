/**
 * Pretrained ONNX Sensory Backbone Manager (Ears + Eyes)
 * ------------------------------------------------------
 * Runs @huggingface/transformers v4 inside a module Web Worker (with automatic
 * main-thread async fallback if worker instantiation is blocked in an iframe),
 * AND provides deterministic zero-latency pure-TS fallback embeddings before
 * any model is downloaded or when running offline / in Node unit tests.
 */

export const EARS_EMBED_DIM = 384;
export const EYES_EMBED_DIM = 128;

export const EARS_MODEL_ID = 'Xenova/all-MiniLM-L6-v2';
export const EYES_MODEL_ID = 'onnx-community/mobilenetv4_conv_small.e2400_r224_in1k';

export type OnnxSenseStatus =
  | 'not_downloaded'
  | 'downloading'
  | 'ready'
  | 'error';

export type OnnxBackendDevice = 'webgpu' | 'wasm' | 'fallback';

export interface OnnxSenseState {
  id: 'ears' | 'eyes';
  label: string;
  modelId: string;
  approxSizeMb: number;
  status: OnnxSenseStatus;
  progress: number; // 0..100
  device: OnnxBackendDevice;
  lastLatencyMs: number;
  error: string | null;
  activeFile: string;
}

export interface OnnxSensesSnapshot {
  ears: OnnxSenseState;
  eyes: OnnxSenseState;
  workerMode: 'worker' | 'main_thread' | 'fallback';
}

const CACHED_HINT_KEY = 'mi_onnx_cached_hint_v1';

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

// Lightweight semantic synonym stems so fallback hash vectors still generalize across indirect phrasing
const SEMANTIC_STEM_ALIASES: ReadonlyArray<[RegExp, string]> = [
  [/\b(dark|dim|gloomy|shadow|cant see|can't see|hard to see|turn on light|lantern|lamp|glow|bright)\b/gi, ' __LIGHT_LAMP__ '],
  [/\b(music|chime|wind|tree|bell|ring|melody)\b/gi, ' __CHIME_TREE__ '],
  [/\b(boat|puddle|splash|sail|water|pond)\b/gi, ' __BOAT_PUDDLE__ '],
  [/\b(sprout|plant|flower|grow|bloom|seed|pot|watering)\b/gi, ' __SPROUT_PLANT__ '],
  [/\b(book|story|read|page|notebook|flip)\b/gi, ' __BOOK_STORY__ '],
  [/\b(sun|sky|cloud|moon|stars|horizon)\b/gi, ' __SUN_SKY__ '],
  [/\b(mail|letter|mailbox|post|message|note)\b/gi, ' __MAIL_NOTE__ '],
  [/\b(draw|sketch|doodle|paint|scribble|illustrate)\b/gi, ' __SKETCH_DRAW__ '],
  [/\b(tic[\s-]?tac[\s-]?toe|noughts|crosses|xo|3x3|grid game)\b/gi, ' __TICTACTOE__ '],
  [/\b(beret|hat|cap|hood)\b/gi, ' __HAT_BERET__ '],
  [/\b(sit|bench|rest|tired|sleepy|nap|cozy)\b/gi, ' __SIT_BENCH__ '],
  [/\b(rain|drizzle|wet|storm|drop)\b/gi, ' __WEATHER_DRIZZLE__ '],
  [/\b(petal|blossom|sakura|pink)\b/gi, ' __WEATHER_PETALS__ '],
  [/\b(breeze|windy|clear|fresh)\b/gi, ' __WEATHER_BREEZE__ '],
  [/\b(morning|dawn|sunrise|early|daytime)\b/gi, ' __SKY_MORNING__ '],
  [/\b(golden|sunset|warm|afternoon|amber)\b/gi, ' __SKY_GOLDEN__ '],
  [/\b(twilight|night|evening|dusk|midnight|late)\b/gi, ' __SKY_TWILIGHT__ '],
  [/\b(love|good girl|cute|sweet|proud|thank|thanks|awesome|amazing|wonderful|nice|adorable|yay|best)\b/gi, ' __SENT_PRAISE__ '],
  [/\b(okay|gentle|safe|here with you|dont worry|don't worry|calm|warm|hug|pat|soft)\b/gi, ' __SENT_COMFORT__ '],
  [/\b(haha|hehe|lol|silly|goofy|tease|tickle|boop|gremlin|cheeky|funny|play)\b/gi, ' __SENT_PLAYFUL__ '],
  [/\b(stop|bad|no!|don't cheat|cheat|annoying|quiet|shut|ugh|rude|scold|fair|rules)\b/gi, ' __SENT_SCOLD__ '],
  [/\b(sad|lonely|miss|tired|sigh|cry|sorry|bored|alone|down)\b/gi, ' __SENT_SAD__ '],
  [/\b(bye|goodbye|see you|goodnight|gn|leaving|later|cya)\b/gi, ' __SENT_FAREWELL__ '],
];

/**
 * Pure-TypeScript instant 384-dim text embedding (character n-grams + word hashes + semantic concepts).
 * Works immediately offline in < 0.2ms before MiniLM-L6-v2 is downloaded, and in Node.js tests.
 */
export function computeFallbackTextEmbedding(rawText: string): Float32Array {
  const vec = new Float32Array(EARS_EMBED_DIM);
  let normalized = rawText
    .toLowerCase()
    .replace(/['’]/g, '')
    .replace(/[^a-z0-9\s_-]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!normalized) return vec;

  // Append lightweight concept tokens for indirect phrasing robustness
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
    const weight = isConcept ? 2.4 : 1.35;
    const h1 = hashStr32(tok, 2166136261);
    const h2 = hashStr32(tok, 0x9e3779b1);
    vec[h1 % EARS_EMBED_DIM] += (h1 & 1 ? 1 : -1) * weight;
    vec[h2 % EARS_EMBED_DIM] += (h2 & 1 ? 1 : -1) * weight * 0.7;

    // Word bigrams
    if (i + 1 < tokens.length && !isConcept) {
      const bi = `${tok}_${tokens[i + 1]}`;
      const hb = hashStr32(bi, 0x85ebca6b);
      vec[hb % EARS_EMBED_DIM] += (hb & 1 ? 1 : -1) * 1.1;
    }

    // Character 3-grams and 4-grams
    if (!isConcept && tok.length >= 3) {
      const padded = `<${tok}>`;
      for (let c = 0; c <= padded.length - 3; c++) {
        const tri = padded.slice(c, c + 3);
        const hc = hashStr32(tri, 0xc2b2ae35);
        vec[hc % EARS_EMBED_DIM] += (hc & 1 ? 1 : -1) * 0.32;
      }
      for (let c = 0; c <= padded.length - 4; c++) {
        const quad = padded.slice(c, c + 4);
        const hq = hashStr32(quad, 0x27d4eb2f);
        vec[hq % EARS_EMBED_DIM] += (hq & 1 ? 1 : -1) * 0.25;
      }
    }
  }

  return l2Normalize(vec);
}

/**
 * Pure-TypeScript instant 128-dim visual embedding from a 20x20 ink density grid
 * and 8 geometric stroke features. Works immediately offline before MobileNetV4 loads.
 */
export function computeFallbackImageEmbedding(
  grid20x20: Float32Array,
  geom8: Float32Array,
): Float32Array {
  const vec = new Float32Array(EYES_EMBED_DIM);

  // 8x8 spatial pooling of the 20x20 ink grid -> 64 dims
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
      vec[by * 8 + bx] = count > 0 ? sum / count : 0;
    }
  }

  // Horizontal and vertical projection profiles (20 + 20 = 40 dims -> bins 64..103)
  for (let y = 0; y < 20; y++) {
    let rowSum = 0;
    for (let x = 0; x < 20; x++) rowSum += grid20x20[y * 20 + x] ?? 0;
    vec[64 + y] = rowSum / 20;
  }
  for (let x = 0; x < 20; x++) {
    let colSum = 0;
    for (let y = 0; y < 20; y++) colSum += grid20x20[y * 20 + x] ?? 0;
    vec[84 + x] = colSum / 20;
  }

  // Radial ring densities (8 rings -> bins 104..111)
  const ringSums = new Float32Array(8);
  const ringCounts = new Float32Array(8);
  for (let y = 0; y < 20; y++) {
    for (let x = 0; x < 20; x++) {
      const dx = (x - 9.5) / 9.5;
      const dy = (y - 9.5) / 9.5;
      const r = Math.min(7, Math.floor(Math.hypot(dx, dy) * 5.6));
      ringSums[r] += grid20x20[y * 20 + x] ?? 0;
      ringCounts[r] += 1;
    }
  }
  for (let r = 0; r < 8; r++) {
    vec[104 + r] = ringCounts[r] > 0 ? ringSums[r] / ringCounts[r] : 0;
  }

  // Diagonal gradients & symmetry cues (8 dims -> bins 112..119)
  let hSym = 0;
  let vSym = 0;
  let diagMain = 0;
  let diagAnti = 0;
  let centerMass = 0;
  let borderMass = 0;
  for (let y = 0; y < 20; y++) {
    for (let x = 0; x < 20; x++) {
      const v = grid20x20[y * 20 + x] ?? 0;
      const vx = grid20x20[y * 20 + (19 - x)] ?? 0;
      const vy = grid20x20[(19 - y) * 20 + x] ?? 0;
      hSym += 1 - Math.abs(v - vx);
      vSym += 1 - Math.abs(v - vy);
      if (Math.abs(x - y) <= 2) diagMain += v;
      if (Math.abs(x + y - 19) <= 2) diagAnti += v;
      if (x >= 6 && x <= 13 && y >= 6 && y <= 13) centerMass += v;
      else borderMass += v;
    }
  }
  vec[112] = hSym / 400;
  vec[113] = vSym / 400;
  vec[114] = diagMain / 96;
  vec[115] = diagAnti / 96;
  vec[116] = centerMass / 64;
  vec[117] = borderMass / 336;
  vec[118] = (centerMass / 64) - (borderMass / 336);
  vec[119] = (diagMain + diagAnti) / 192;

  // Geometric descriptors (8 dims -> bins 120..127)
  for (let i = 0; i < 8; i++) {
    vec[120 + i] = (geom8[i] ?? 0) * 1.25;
  }

  return l2Normalize(vec);
}

interface PendingRpc {
  resolve: (data: Record<string, unknown>) => void;
  reject: (err: Error) => void;
}

/**
 * Singleton ONNX Sensory Controller:
 * - Lazy-loaded, never blocks app startup.
 * - Uses module Web Worker with clean main-thread async fallback if worker fails in iframe.
 * - Auto-loads quietly in background only if models were previously cached.
 */
class OnnxSensesManager {
  private worker: Worker | null = null;
  private workerFailed = false;
  private workerMode: 'worker' | 'main_thread' | 'fallback' = 'fallback';
  private rpcSeq = 1;
  private pending = new Map<number, PendingRpc>();
  private listeners = new Set<() => void>();
  private earsReadyListeners = new Set<() => void>();
  private eyesReadyListeners = new Set<() => void>();
  private mainThreadEars: ((text: string, opts?: Record<string, unknown>) => Promise<unknown>) | null = null;
  private mainThreadEyes: ((img: unknown, opts?: Record<string, unknown>) => Promise<unknown>) | null = null;
  private earsLoadPromise: Promise<boolean> | null = null;
  private eyesLoadPromise: Promise<boolean> | null = null;

  private state: OnnxSensesSnapshot = {
    ears: {
      id: 'ears',
      label: 'ONNX Ears',
      modelId: EARS_MODEL_ID,
      approxSizeMb: 23,
      status: 'not_downloaded',
      progress: 0,
      device: 'fallback',
      lastLatencyMs: 0,
      error: null,
      activeFile: '',
    },
    eyes: {
      id: 'eyes',
      label: 'ONNX Eyes',
      modelId: EYES_MODEL_ID,
      approxSizeMb: 18,
      status: 'not_downloaded',
      progress: 0,
      device: 'fallback',
      lastLatencyMs: 0,
      error: null,
      activeFile: '',
    },
    workerMode: 'fallback',
  };

  private emit(): void {
    this.state = {
      ears: { ...this.state.ears },
      eyes: { ...this.state.eyes },
      workerMode: this.workerMode,
    };
    this.listeners.forEach((fn) => fn());
  }

  public getSnapshot(): OnnxSensesSnapshot {
    return this.state;
  }

  public subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  public onEarsReady(fn: () => void): () => void {
    this.earsReadyListeners.add(fn);
    return () => {
      this.earsReadyListeners.delete(fn);
    };
  }

  public onEyesReady(fn: () => void): () => void {
    this.eyesReadyListeners.add(fn);
    return () => {
      this.eyesReadyListeners.delete(fn);
    };
  }

  /** Called on app startup: never blocks, only auto-warms if previously cached in browser Cache API. */
  public async initBackgroundIfCached(): Promise<void> {
    if (typeof window === 'undefined') return;
    try {
      const hint = window.localStorage.getItem(CACHED_HINT_KEY);
      if (!hint) return;
      const parsed = JSON.parse(hint) as { ears?: boolean; eyes?: boolean };
      if (parsed.ears) {
        void this.loadEars();
      }
      if (parsed.eyes) {
        void this.loadEyes();
      }
    } catch {
      // ignore storage errors
    }
  }

  private writeCachedHint(patch: { ears?: boolean; eyes?: boolean }): void {
    if (typeof window === 'undefined') return;
    try {
      const prevRaw = window.localStorage.getItem(CACHED_HINT_KEY);
      const prev = prevRaw ? (JSON.parse(prevRaw) as { ears?: boolean; eyes?: boolean }) : {};
      const next = { ...prev, ...patch };
      if (!next.ears && !next.eyes) {
        window.localStorage.removeItem(CACHED_HINT_KEY);
      } else {
        window.localStorage.setItem(CACHED_HINT_KEY, JSON.stringify(next));
      }
    } catch {
      // ignore
    }
  }

  private ensureWorker(): Worker | null {
    if (this.worker) return this.worker;
    if (this.workerFailed || typeof Worker === 'undefined' || typeof window === 'undefined') {
      return null;
    }
    try {
      const worker = new Worker(new URL('./onnxSensesWorker.ts', import.meta.url), {
        type: 'module',
      });
      worker.onmessage = (evt: MessageEvent<Record<string, unknown>>) => {
        const msg = evt.data;
        if (msg.type === 'progress') {
          const sense = msg.sense === 'eyes' ? 'eyes' : 'ears';
          this.state[sense].status = 'downloading';
          this.state[sense].progress = Number(msg.progress) || 0;
          this.state[sense].activeFile = String(msg.file ?? '');
          this.emit();
          return;
        }
        const id = Number(msg.id);
        const pending = this.pending.get(id);
        if (!pending) return;
        this.pending.delete(id);
        if (msg.ok) {
          pending.resolve(msg);
        } else {
          pending.reject(new Error(String(msg.error || 'ONNX worker error')));
        }
      };
      worker.onerror = () => {
        this.workerFailed = true;
        this.worker = null;
        this.workerMode = 'main_thread';
        this.pending.forEach((p) => p.reject(new Error('Worker failed, falling back to main thread')));
        this.pending.clear();
        this.emit();
      };
      this.worker = worker;
      this.workerMode = 'worker';
      return worker;
    } catch {
      this.workerFailed = true;
      this.workerMode = 'main_thread';
      return null;
    }
  }

  private callWorker(
    payload: Record<string, unknown>,
    transfer?: Transferable[],
  ): Promise<Record<string, unknown>> {
    const worker = this.ensureWorker();
    if (!worker) {
      return Promise.reject(new Error('Worker unavailable'));
    }
    const id = this.rpcSeq++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      try {
        if (transfer && transfer.length > 0) {
          worker.postMessage({ ...payload, id }, transfer);
        } else {
          worker.postMessage({ ...payload, id });
        }
      } catch (err) {
        this.pending.delete(id);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  private async loadMainThreadSense(sense: 'ears' | 'eyes'): Promise<OnnxBackendDevice> {
    this.workerMode = 'main_thread';
    const mod = await import('@huggingface/transformers');
    mod.env.allowLocalModels = false;
    mod.env.useBrowserCache = true;
    const hasGpu =
      typeof navigator !== 'undefined' &&
      'gpu' in navigator &&
      Boolean((navigator as Navigator & { gpu?: unknown }).gpu);

    const progress_callback = (evt: Record<string, unknown>) => {
      if (typeof evt.progress === 'number') {
        this.state[sense].status = 'downloading';
        this.state[sense].progress = Math.max(0, Math.min(100, Math.round(evt.progress)));
        this.state[sense].activeFile = typeof evt.file === 'string' ? evt.file : '';
        this.emit();
      }
    };

    const tryDevice = async (device: 'webgpu' | 'wasm') => {
      if (sense === 'ears') {
        this.mainThreadEars = (await mod.pipeline('feature-extraction', EARS_MODEL_ID, {
          device,
          dtype: 'q8',
          progress_callback,
        } as Record<string, unknown>)) as unknown as (
          text: string,
          opts?: Record<string, unknown>,
        ) => Promise<unknown>;
      } else {
        this.mainThreadEyes = (await mod.pipeline(
          'image-feature-extraction',
          EYES_MODEL_ID,
          {
            device,
            dtype: 'q8',
            progress_callback,
          } as Record<string, unknown>,
        )) as unknown as (img: unknown, opts?: Record<string, unknown>) => Promise<unknown>;
      }
      return device;
    };

    if (hasGpu) {
      try {
        return await tryDevice('webgpu');
      } catch {
        // fallback to wasm
      }
    }
    return await tryDevice('wasm');
  }

  public async loadEars(): Promise<boolean> {
    if (this.state.ears.status === 'ready') return true;
    if (this.earsLoadPromise) return this.earsLoadPromise;

    this.state.ears.status = 'downloading';
    this.state.ears.progress = 2;
    this.state.ears.error = null;
    this.emit();

    this.earsLoadPromise = (async () => {
      try {
        let device: OnnxBackendDevice = 'wasm';
        let latencyMs = 0;
        try {
          const res = await this.callWorker({ type: 'load_ears' });
          device = (res.device as OnnxBackendDevice) ?? 'wasm';
          latencyMs = Number(res.latencyMs) || 0;
        } catch {
          const t0 = performance.now();
          device = await this.loadMainThreadSense('ears');
          latencyMs = Math.round(performance.now() - t0);
        }

        this.state.ears.status = 'ready';
        this.state.ears.progress = 100;
        this.state.ears.device = device;
        this.state.ears.lastLatencyMs = latencyMs;
        this.state.ears.error = null;
        this.state.ears.activeFile = '';
        this.writeCachedHint({ ears: true });
        this.emit();
        this.earsReadyListeners.forEach((fn) => fn());
        return true;
      } catch (err) {
        this.state.ears.status = 'error';
        this.state.ears.error =
          err instanceof Error ? err.message : 'Network error downloading ONNX Ears';
        this.state.ears.device = 'fallback';
        this.emit();
        return false;
      } finally {
        this.earsLoadPromise = null;
      }
    })();

    return this.earsLoadPromise;
  }

  public async loadEyes(): Promise<boolean> {
    if (this.state.eyes.status === 'ready') return true;
    if (this.eyesLoadPromise) return this.eyesLoadPromise;

    this.state.eyes.status = 'downloading';
    this.state.eyes.progress = 2;
    this.state.eyes.error = null;
    this.emit();

    this.eyesLoadPromise = (async () => {
      try {
        let device: OnnxBackendDevice = 'wasm';
        let latencyMs = 0;
        try {
          const res = await this.callWorker({ type: 'load_eyes' });
          device = (res.device as OnnxBackendDevice) ?? 'wasm';
          latencyMs = Number(res.latencyMs) || 0;
        } catch {
          const t0 = performance.now();
          device = await this.loadMainThreadSense('eyes');
          latencyMs = Math.round(performance.now() - t0);
        }

        this.state.eyes.status = 'ready';
        this.state.eyes.progress = 100;
        this.state.eyes.device = device;
        this.state.eyes.lastLatencyMs = latencyMs;
        this.state.eyes.error = null;
        this.state.eyes.activeFile = '';
        this.writeCachedHint({ eyes: true });
        this.emit();
        this.eyesReadyListeners.forEach((fn) => fn());
        return true;
      } catch (err) {
        this.state.eyes.status = 'error';
        this.state.eyes.error =
          err instanceof Error ? err.message : 'Network error downloading ONNX Eyes';
        this.state.eyes.device = 'fallback';
        this.emit();
        return false;
      } finally {
        this.eyesLoadPromise = null;
      }
    })();

    return this.eyesLoadPromise;
  }

  public async downloadAndCacheAll(): Promise<{ earsOk: boolean; eyesOk: boolean }> {
    const [earsOk, eyesOk] = await Promise.all([this.loadEars(), this.loadEyes()]);
    return { earsOk, eyesOk };
  }

  public async clearCachedModels(): Promise<void> {
    try {
      if (this.worker) {
        await this.callWorker({ type: 'clear_cache' });
      }
    } catch {
      // ignore
    }
    this.mainThreadEars = null;
    this.mainThreadEyes = null;
    if (typeof caches !== 'undefined') {
      try {
        const names = await caches.keys();
        await Promise.all(
          names
            .filter((n) => n.toLowerCase().includes('transformers'))
            .map((n) => caches.delete(n)),
        );
      } catch {
        // ignore
      }
    }
    this.writeCachedHint({ ears: false, eyes: false });
    this.state.ears = {
      ...this.state.ears,
      status: 'not_downloaded',
      progress: 0,
      device: 'fallback',
      lastLatencyMs: 0,
      error: null,
      activeFile: '',
    };
    this.state.eyes = {
      ...this.state.eyes,
      status: 'not_downloaded',
      progress: 0,
      device: 'fallback',
      lastLatencyMs: 0,
      error: null,
      activeFile: '',
    };
    this.emit();
  }

  /**
   * Computes a 384-dim sentence embedding.
   * Uses ONNX MiniLM-L6-v2 when ready, otherwise instant pure-TS fallback (< 1ms).
   */
  public async embedText(text: string): Promise<{
    vector: Float32Array;
    backend: 'onnx' | 'fallback';
    device: OnnxBackendDevice;
    latencyMs: number;
  }> {
    const t0 = performance.now();
    if (this.state.ears.status === 'ready') {
      try {
        if (this.worker) {
          const res = await this.callWorker({ type: 'embed_text', text });
          const vec = res.vector as Float32Array;
          const ms = Number(res.latencyMs) || Math.max(1, Math.round(performance.now() - t0));
          this.state.ears.lastLatencyMs = ms;
          this.emit();
          return {
            vector: vec,
            backend: 'onnx',
            device: this.state.ears.device,
            latencyMs: ms,
          };
        }
        if (this.mainThreadEars) {
          const out = (await this.mainThreadEars(text, {
            pooling: 'mean',
            normalize: true,
          })) as { data?: ArrayLike<number> };
          if (out?.data) {
            const vec = new Float32Array(EARS_EMBED_DIM);
            const len = Math.min(EARS_EMBED_DIM, out.data.length);
            for (let i = 0; i < len; i++) vec[i] = Number(out.data[i]) || 0;
            const ms = Math.max(1, Math.round(performance.now() - t0));
            this.state.ears.lastLatencyMs = ms;
            this.emit();
            return {
              vector: l2Normalize(vec),
              backend: 'onnx',
              device: this.state.ears.device,
              latencyMs: ms,
            };
          }
        }
      } catch {
        // fall through cleanly to pure-TS fallback
      }
    }

    const vector = computeFallbackTextEmbedding(text);
    const ms = Math.max(1, Math.round(performance.now() - t0));
    return {
      vector,
      backend: 'fallback',
      device: 'fallback',
      latencyMs: ms,
    };
  }

  /**
   * Computes a 128-dim visual feature vector from a cropped 224x224 canvas image.
   * Uses ONNX MobileNetV4 when ready, otherwise instant pure-TS ink+geometry vector.
   */
  public async embedImage(
    rgba224: Uint8ClampedArray | null,
    width: number,
    height: number,
    fallbackGrid20x20: Float32Array,
    fallbackGeom8: Float32Array,
  ): Promise<{
    vector: Float32Array;
    backend: 'onnx' | 'fallback';
    device: OnnxBackendDevice;
    latencyMs: number;
  }> {
    const t0 = performance.now();
    if (this.state.eyes.status === 'ready' && rgba224) {
      try {
        if (this.worker) {
          const copy = new Uint8ClampedArray(rgba224);
          const res = await this.callWorker(
            { type: 'embed_image', rgba: copy, width, height },
            [copy.buffer],
          );
          const vec = res.vector as Float32Array;
          const ms = Number(res.latencyMs) || Math.max(1, Math.round(performance.now() - t0));
          this.state.eyes.lastLatencyMs = ms;
          this.emit();
          return {
            vector: vec,
            backend: 'onnx',
            device: this.state.eyes.device,
            latencyMs: ms,
          };
        }
        if (this.mainThreadEyes) {
          const mod = await import('@huggingface/transformers');
          const rawImg = new mod.RawImage(rgba224, width, height, 4);
          const out = (await this.mainThreadEyes(rawImg)) as { data?: ArrayLike<number> };
          if (out?.data) {
            const vec = new Float32Array(EYES_EMBED_DIM);
            for (let i = 0; i < out.data.length; i++) {
              vec[i % EYES_EMBED_DIM] += Number(out.data[i]) || 0;
            }
            const ms = Math.max(1, Math.round(performance.now() - t0));
            this.state.eyes.lastLatencyMs = ms;
            this.emit();
            return {
              vector: l2Normalize(vec),
              backend: 'onnx',
              device: this.state.eyes.device,
              latencyMs: ms,
            };
          }
        }
      } catch {
        // fall through to pure-TS fallback
      }
    }

    const vector = computeFallbackImageEmbedding(fallbackGrid20x20, fallbackGeom8);
    const ms = Math.max(1, Math.round(performance.now() - t0));
    return {
      vector,
      backend: 'fallback',
      device: 'fallback',
      latencyMs: ms,
    };
  }
}

export const onnxSenses = new OnnxSensesManager();
