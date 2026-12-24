/**
 * Off-Thread Neural Cortex Kernel (`miBrainWorkerKernel.ts`)
 * ----------------------------------------------------------
 * Pure, DOM-free 64-dim GRU + 7-Drive Emotional Homeostasis + Bounded Plasticity
 * + Semantic Concept-Cluster Episodic Memory engine.
 *
 * Runs identically inside the dedicated Web Worker (`miBrainWorkerThread.ts`) AND
 * in transparent main-thread fallback mode when a WebView restricts Workers.
 */

import {
  mergeCoreAndEpisodicRecall,
  rankSemanticMemories,
  runDreamConsolidation,
  tokenizeSemanticText,
  extractConceptClusterWeights,
  type DreamConsolidationOutput,
  type SemanticMemoryHit,
  type SemanticMemoryRecord,
} from './miSemanticMemory';

export const WORKER_GRU_DIM = 64;
const WORKER_INPUT_DIM = 16;

export interface WorkerHomeostaticDrives {
  loneliness: number; // 0..1
  warmth: number; // 0..1
  curiosity: number; // 0..1
  playfulness: number; // 0..1
  energy: number; // 0..1
  trust: number; // 0..1
  grudge: number; // 0..1
}

export interface WorkerSensoryPulse {
  userPresent?: boolean;
  avatarDistanceM?: number | null;
  isNight?: boolean;
  isRaining?: boolean;
  isDrawing?: boolean;
  externalGrudge?: number;
  externalLoneliness?: number;
  externalEnergy?: number;
  externalWarmth?: number;
}

export interface WorkerRecalledMemorySummary {
  id: string;
  text: string;
  tier: 'core' | 'episodic';
  scorePct: number;
  semanticPct: number;
  saliencePct: number;
  clusters: string[];
  createdAt: number;
}

export type BrainWorkerMode = 'off_thread_active' | 'main_thread_fallback' | 'initializing';

export interface BrainWorkerSnapshot {
  mode: BrainWorkerMode;
  statusLabel: string;
  tickCount: number;
  lastStepMs: number;
  gruNorm: number;
  gruSummary4: [number, number, number, number];
  drives: WorkerHomeostaticDrives;
  plasticityUpdates: number;
  plasticityBias: number; // bounded [-0.35..+0.35]
  memoryCount: number;
  topRecalledMemories: WorkerRecalledMemorySummary[];
  lastQuery: string;
  lastDreamLetter: string | null;
  updatedAt: number;
}

export type BrainWorkerRequest =
  | { id: number; type: 'ping' }
  | { id: number; type: 'tick'; dtSec: number; pulse?: WorkerSensoryPulse }
  | { id: number; type: 'sync_pulse'; pulse: WorkerSensoryPulse }
  | {
      id: number;
      type: 'process_event';
      text: string;
      valenceHint?: number;
      arousalHint?: number;
      pulse?: WorkerSensoryPulse;
      topK?: number;
    }
  | {
      id: number;
      type: 'apply_plasticity';
      reward: number;
      reason: string;
    }
  | {
      id: number;
      type: 'sync_memories';
      records: SemanticMemoryRecord[];
    }
  | {
      id: number;
      type: 'query_memories';
      query: string;
      topK?: number;
      nowMs?: number;
    }
  | {
      id: number;
      type: 'consolidate_dreams';
      nowMs?: number;
    }
  | {
      id: number;
      type: 'nudge_drives';
      deltas: Partial<WorkerHomeostaticDrives>;
    };

export type BrainWorkerResponse =
  | {
      id: number;
      type: 'pong';
      snapshot: BrainWorkerSnapshot;
    }
  | {
      id: number;
      type: 'snapshot';
      snapshot: BrainWorkerSnapshot;
    }
  | {
      id: number;
      type: 'query_result';
      hits: SemanticMemoryHit[];
      formattedHeader: string | null;
      snapshot: BrainWorkerSnapshot;
    }
  | {
      id: number;
      type: 'dream_result';
      result: DreamConsolidationOutput;
      snapshot: BrainWorkerSnapshot;
    };

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function sigmoid(x: number): number {
  if (x >= 10) return 1;
  if (x <= -10) return 0;
  return 1 / (1 + Math.exp(-x));
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const DEFAULT_WORKER_DRIVES: WorkerHomeostaticDrives = {
  loneliness: 0.28,
  warmth: 0.56,
  curiosity: 0.54,
  playfulness: 0.48,
  energy: 0.74,
  trust: 0.62,
  grudge: 0.0,
};

export class MiBrainWorkerKernel {
  // 64-dim GRU hidden state & deterministic compact weights (zero GC inside step)
  private readonly h = new Float32Array(WORKER_GRU_DIM);
  private readonly xIn = new Float32Array(WORKER_INPUT_DIM);
  private readonly wZ = new Float32Array(WORKER_GRU_DIM * WORKER_INPUT_DIM);
  private readonly uZ = new Float32Array(WORKER_GRU_DIM * WORKER_GRU_DIM);
  private readonly wR = new Float32Array(WORKER_GRU_DIM * WORKER_INPUT_DIM);
  private readonly uR = new Float32Array(WORKER_GRU_DIM * WORKER_GRU_DIM);
  private readonly wH = new Float32Array(WORKER_GRU_DIM * WORKER_INPUT_DIM);
  private readonly uH = new Float32Array(WORKER_GRU_DIM * WORKER_GRU_DIM);
  private readonly zBuf = new Float32Array(WORKER_GRU_DIM);
  private readonly rBuf = new Float32Array(WORKER_GRU_DIM);

  private drives: WorkerHomeostaticDrives = { ...DEFAULT_WORKER_DRIVES };
  private lastPulse: WorkerSensoryPulse = {};
  private records: SemanticMemoryRecord[] = [];
  private topRecalled: WorkerRecalledMemorySummary[] = [];
  private lastQuery = '';
  private lastDreamLetter: string | null = null;
  private plasticityUpdates = 0;
  private plasticityBias = 0;
  private tickCount = 0;
  private lastStepMs = 0.1;
  private lastUserEventAtMs = 0;
  private gruNorm = 0;
  private readonly mode: BrainWorkerMode;

  constructor(mode: BrainWorkerMode = 'off_thread_active', seed = 0x4d695732) {
    this.mode = mode;
    const rng = mulberry32(seed);
    const initMat = (arr: Float32Array, scale: number) => {
      for (let i = 0; i < arr.length; i++) {
        arr[i] = (rng() * 2 - 1) * scale;
      }
    };
    initMat(this.wZ, 0.28);
    initMat(this.uZ, 0.14);
    initMat(this.wR, 0.28);
    initMat(this.uR, 0.14);
    initMat(this.wH, 0.32);
    initMat(this.uH, 0.16);
    this.stepGru(0, 0);
  }

  public syncPulse(pulse: WorkerSensoryPulse): void {
    this.lastPulse = { ...this.lastPulse, ...pulse };
    if (typeof pulse.externalGrudge === 'number' && Number.isFinite(pulse.externalGrudge)) {
      this.drives.grudge = clamp(pulse.externalGrudge, 0, 1);
    }
    if (typeof pulse.externalLoneliness === 'number' && Number.isFinite(pulse.externalLoneliness)) {
      this.drives.loneliness = clamp(
        this.drives.loneliness * 0.7 + pulse.externalLoneliness * 0.3,
        0,
        1,
      );
    }
    if (typeof pulse.externalEnergy === 'number' && Number.isFinite(pulse.externalEnergy)) {
      this.drives.energy = clamp(this.drives.energy * 0.75 + pulse.externalEnergy * 0.25, 0, 1);
    }
    if (typeof pulse.externalWarmth === 'number' && Number.isFinite(pulse.externalWarmth)) {
      this.drives.warmth = clamp(this.drives.warmth * 0.75 + pulse.externalWarmth * 0.25, 0, 1);
    }
  }

  public syncMemories(records: SemanticMemoryRecord[]): void {
    this.records = records.slice(0, 160);
  }

  /**
   * 2 Hz background emotional homeostasis + 64-dim GRU step.
   */
  public stepHomeostasis(dtSec: number, pulse?: WorkerSensoryPulse): BrainWorkerSnapshot {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (pulse) this.syncPulse(pulse);

    const dt = clamp(Number.isFinite(dtSec) ? dtSec : 0.5, 0.05, 5.0);
    const p = this.lastPulse;
    const d = this.drives;

    const recentlyChatted =
      this.lastUserEventAtMs > 0 && Date.now() - this.lastUserEventAtMs < 180_000;
    const userClose =
      recentlyChatted ||
      (p.userPresent && typeof p.avatarDistanceM === 'number' && p.avatarDistanceM < 5.5);
    const userNearby = p.userPresent && typeof p.avatarDistanceM === 'number' && p.avatarDistanceM < 12.0;

    // 1. Loneliness drifts slowly up only when truly alone, melts quickly whenever user is close or chatting
    if (userClose) {
      d.loneliness = clamp(d.loneliness - 0.025 * dt, 0.05, 1);
      d.warmth = clamp(d.warmth + (0.008 - d.grudge * 0.006) * dt, 0.1, 1);
    } else if (userNearby) {
      d.loneliness = clamp(d.loneliness - 0.006 * dt, 0.08, 1);
      d.warmth = clamp(d.warmth + 0.002 * dt, 0.1, 1);
    } else {
      d.loneliness = clamp(d.loneliness + 0.003 * dt, 0.08, 0.85);
      d.warmth = clamp(d.warmth + (0.52 + this.plasticityBias * 0.25 - d.warmth) * 0.008 * dt, 0.1, 1);
    }

    // 2. Energy gently lowers at night or while drawing, recovers softly during calm daytime
    const energyTarget = p.isNight ? 0.38 : p.isRaining ? 0.58 : 0.76;
    d.energy = clamp(d.energy + (energyTarget - d.energy) * 0.015 * dt, 0.15, 1);

    // 3. Curiosity & playfulness follow energy, weather, and grudge suppression
    const curTarget = p.isDrawing ? 0.72 : p.isRaining ? 0.56 : 0.6;
    d.curiosity = clamp(d.curiosity + (curTarget - d.curiosity) * 0.02 * dt, 0.15, 1);

    const playTarget = clamp(
      (0.55 + this.plasticityBias * 0.2) * (0.4 + d.energy * 0.6) * (1 - d.grudge * 0.75),
      0.08,
      0.95,
    );
    d.playfulness = clamp(d.playfulness + (playTarget - d.playfulness) * 0.025 * dt, 0.05, 1);

    // 4. Trust slowly stabilizes from warmth & low grudge; grudge decays very gently over time
    const trustTarget = clamp(0.55 + (d.warmth - 0.5) * 0.45 - d.grudge * 0.35 + this.plasticityBias * 0.3, 0.1, 0.98);
    d.trust = clamp(d.trust + (trustTarget - d.trust) * 0.01 * dt, 0.1, 1);
    if (typeof p.externalGrudge !== 'number') {
      d.grudge = clamp(d.grudge - 0.0025 * dt, 0, 1);
    }

    // Step 64-dim GRU with normalized drive state
    this.stepGru(0, 0);
    this.tickCount += 1;
    const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.lastStepMs = Number(Math.max(0.02, t1 - t0).toFixed(2));
    return this.getSnapshot();
  }

  public processEvent(params: {
    text: string;
    valenceHint?: number;
    arousalHint?: number;
    pulse?: WorkerSensoryPulse;
    topK?: number;
    nowMs?: number;
  }): {
    hits: SemanticMemoryHit[];
    formattedHeader: string | null;
    snapshot: BrainWorkerSnapshot;
  } {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (params.pulse) this.syncPulse(params.pulse);
    this.lastUserEventAtMs = params.nowMs ?? Date.now();

    // Active conversation immediately relieves loneliness so Mi never thinks she is alone while chatting
    this.drives.loneliness = clamp(this.drives.loneliness - 0.35, 0.05, 0.28);
    this.drives.curiosity = clamp(this.drives.curiosity + 0.04, 0, 1);

    const tokens = tokenizeSemanticText(params.text);
    const clusters = extractConceptClusterWeights(tokens);

    // Nudge homeostatic drives from semantic cluster signals
    if ((clusters.get('affection') ?? 0) > 0) {
      this.drives.warmth = clamp(this.drives.warmth + 0.08, 0, 1);
      this.drives.loneliness = clamp(this.drives.loneliness - 0.09, 0, 1);
      this.drives.trust = clamp(this.drives.trust + 0.04, 0, 1);
    }
    if ((clusters.get('play') ?? 0) > 0) {
      this.drives.playfulness = clamp(this.drives.playfulness + 0.09, 0, 1);
      this.drives.curiosity = clamp(this.drives.curiosity + 0.05, 0, 1);
    }
    if ((clusters.get('art') ?? 0) > 0) {
      this.drives.curiosity = clamp(this.drives.curiosity + 0.07, 0, 1);
    }
    if ((clusters.get('apology') ?? 0) > 0) {
      this.drives.grudge = clamp(this.drives.grudge - 0.08, 0, 1);
      this.drives.warmth = clamp(this.drives.warmth + 0.04, 0, 1);
    }

    const vHint = clamp(params.valenceHint ?? 0, -1, 1);
    const aHint = clamp(params.arousalHint ?? 0, -1, 1);
    this.stepGru(vHint, aHint);

    const merged = mergeCoreAndEpisodicRecall(params.text, this.records, {
      limit: params.topK ?? 4,
      nowMs: params.nowMs ?? Date.now(),
    });
    this.lastQuery = params.text.slice(0, 80);
    this.topRecalled = merged.hits.map((h) => ({
      id: h.record.id,
      text: h.record.text,
      tier: h.record.tier,
      scorePct: Math.round(h.score * 100),
      semanticPct: Math.round(h.semanticSimilarity * 100),
      saliencePct: Math.round(h.emotionalSalience * 100),
      clusters: h.matchedClusters,
      createdAt: h.record.createdAt,
    }));

    this.tickCount += 1;
    const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.lastStepMs = Number(Math.max(0.02, t1 - t0).toFixed(2));
    return {
      hits: merged.hits,
      formattedHeader: merged.formattedHeader,
      snapshot: this.getSnapshot(),
    };
  }

  public queryMemories(
    query: string,
    topK = 4,
    nowMs = Date.now(),
  ): {
    hits: SemanticMemoryHit[];
    formattedHeader: string | null;
    snapshot: BrainWorkerSnapshot;
  } {
    const merged = mergeCoreAndEpisodicRecall(query, this.records, { limit: topK, nowMs });
    this.lastQuery = query.slice(0, 80);
    if (merged.hits.length > 0) {
      this.topRecalled = merged.hits.map((h) => ({
        id: h.record.id,
        text: h.record.text,
        tier: h.record.tier,
        scorePct: Math.round(h.score * 100),
        semanticPct: Math.round(h.semanticSimilarity * 100),
        saliencePct: Math.round(h.emotionalSalience * 100),
        clusters: h.matchedClusters,
        createdAt: h.record.createdAt,
      }));
    }
    return {
      hits: merged.hits,
      formattedHeader: merged.formattedHeader,
      snapshot: this.getSnapshot(),
    };
  }

  public applyPlasticity(reward: number, _reason: string): BrainWorkerSnapshot {
    const r = clamp(reward, -1, 1);
    this.plasticityBias = clamp(this.plasticityBias * 0.992 + r * 0.045, -0.35, 0.35);
    this.plasticityUpdates += 1;
    if (r > 0) {
      this.drives.warmth = clamp(this.drives.warmth + r * 0.05, 0, 1);
      this.drives.trust = clamp(this.drives.trust + r * 0.03, 0, 1);
    } else if (r < 0) {
      this.drives.grudge = clamp(this.drives.grudge - r * 0.06, 0, 1);
    }
    this.stepGru(r * 0.5, Math.abs(r) * 0.3);
    return this.getSnapshot();
  }

  public consolidateDreams(nowMs = Date.now()): {
    result: DreamConsolidationOutput;
    snapshot: BrainWorkerSnapshot;
  } {
    const result = runDreamConsolidation(this.records, nowMs);
    this.lastDreamLetter = result.mailboxLetter;
    // Also refresh top semantic hits around the dominant dream theme
    const hits = rankSemanticMemories(result.coreInsights.join(' '), this.records, {
      topK: 4,
      nowMs,
    });
    if (hits.length > 0) {
      this.topRecalled = hits.map((h) => ({
        id: h.record.id,
        text: h.record.text,
        tier: h.record.tier,
        scorePct: Math.round(h.score * 100),
        semanticPct: Math.round(h.semanticSimilarity * 100),
        saliencePct: Math.round(h.emotionalSalience * 100),
        clusters: h.matchedClusters,
        createdAt: h.record.createdAt,
      }));
    }
    return { result, snapshot: this.getSnapshot() };
  }

  private stepGru(valenceHint: number, arousalHint: number): void {
    const x = this.xIn;
    const d = this.drives;
    x[0] = d.loneliness * 2 - 1;
    x[1] = d.warmth * 2 - 1;
    x[2] = d.curiosity * 2 - 1;
    x[3] = d.playfulness * 2 - 1;
    x[4] = d.energy * 2 - 1;
    x[5] = d.trust * 2 - 1;
    x[6] = d.grudge * 2 - 1;
    x[7] = this.plasticityBias * 2.5;
    x[8] = valenceHint;
    x[9] = arousalHint;
    x[10] = this.lastPulse.userPresent ? 1 : -1;
    x[11] = this.lastPulse.isNight ? 1 : -1;
    x[12] = this.lastPulse.isRaining ? 1 : -1;
    x[13] = this.lastPulse.isDrawing ? 1 : -1;
    x[14] =
      typeof this.lastPulse.avatarDistanceM === 'number'
        ? clamp(1 - this.lastPulse.avatarDistanceM / 15, -1, 1)
        : 0;
    x[15] = Math.sin(this.tickCount * 0.15);

    const h = this.h;
    const zBuf = this.zBuf;
    const rBuf = this.rBuf;

    for (let i = 0; i < WORKER_GRU_DIM; i++) {
      const wOff = i * WORKER_INPUT_DIM;
      const uOff = i * WORKER_GRU_DIM;
      let az = 0.45; // smooth emotional retention bias
      let ar = 0.1;
      for (let j = 0; j < WORKER_INPUT_DIM; j += 4) {
        const x0 = x[j], x1 = x[j + 1], x2 = x[j + 2], x3 = x[j + 3];
        az += this.wZ[wOff + j] * x0 + this.wZ[wOff + j + 1] * x1 + this.wZ[wOff + j + 2] * x2 + this.wZ[wOff + j + 3] * x3;
        ar += this.wR[wOff + j] * x0 + this.wR[wOff + j + 1] * x1 + this.wR[wOff + j + 2] * x2 + this.wR[wOff + j + 3] * x3;
      }
      for (let j = 0; j < WORKER_GRU_DIM; j += 4) {
        const h0 = h[j], h1 = h[j + 1], h2 = h[j + 2], h3 = h[j + 3];
        az += this.uZ[uOff + j] * h0 + this.uZ[uOff + j + 1] * h1 + this.uZ[uOff + j + 2] * h2 + this.uZ[uOff + j + 3] * h3;
        ar += this.uR[uOff + j] * h0 + this.uR[uOff + j + 1] * h1 + this.uR[uOff + j + 2] * h2 + this.uR[uOff + j + 3] * h3;
      }
      zBuf[i] = sigmoid(az);
      rBuf[i] = sigmoid(ar);
    }

    let sq = 0;
    for (let i = 0; i < WORKER_GRU_DIM; i++) {
      const wOff = i * WORKER_INPUT_DIM;
      const uOff = i * WORKER_GRU_DIM;
      let ah = 0;
      for (let j = 0; j < WORKER_INPUT_DIM; j += 4) {
        ah +=
          this.wH[wOff + j] * x[j] +
          this.wH[wOff + j + 1] * x[j + 1] +
          this.wH[wOff + j + 2] * x[j + 2] +
          this.wH[wOff + j + 3] * x[j + 3];
      }
      for (let j = 0; j < WORKER_GRU_DIM; j += 4) {
        ah +=
          this.uH[uOff + j] * (rBuf[j] * h[j]) +
          this.uH[uOff + j + 1] * (rBuf[j + 1] * h[j + 1]) +
          this.uH[uOff + j + 2] * (rBuf[j + 2] * h[j + 2]) +
          this.uH[uOff + j + 3] * (rBuf[j + 3] * h[j + 3]);
      }
      const cand = Math.tanh(ah);
      const keep = clamp(zBuf[i] * 0.45 + 0.42, 0.25, 0.94);
      const next = keep * h[i] + (1 - keep) * cand;
      h[i] = next;
      sq += next * next;
    }
    this.gruNorm = Math.sqrt(sq);
  }

  public getSnapshot(): BrainWorkerSnapshot {
    return {
      mode: this.mode,
      statusLabel:
        this.mode === 'off_thread_active'
          ? 'Off-Thread Active'
          : this.mode === 'main_thread_fallback'
            ? 'Main-Thread Fallback'
            : 'Initializing',
      tickCount: this.tickCount,
      lastStepMs: this.lastStepMs,
      gruNorm: Number(this.gruNorm.toFixed(3)),
      gruSummary4: [
        Number(this.h[0].toFixed(3)),
        Number(this.h[16].toFixed(3)),
        Number(this.h[32].toFixed(3)),
        Number(this.h[48].toFixed(3)),
      ],
      drives: {
        loneliness: Number(this.drives.loneliness.toFixed(3)),
        warmth: Number(this.drives.warmth.toFixed(3)),
        curiosity: Number(this.drives.curiosity.toFixed(3)),
        playfulness: Number(this.drives.playfulness.toFixed(3)),
        energy: Number(this.drives.energy.toFixed(3)),
        trust: Number(this.drives.trust.toFixed(3)),
        grudge: Number(this.drives.grudge.toFixed(3)),
      },
      plasticityUpdates: this.plasticityUpdates,
      plasticityBias: Number(this.plasticityBias.toFixed(3)),
      memoryCount: this.records.length,
      topRecalledMemories: this.topRecalled,
      lastQuery: this.lastQuery,
      lastDreamLetter: this.lastDreamLetter,
      updatedAt: Date.now(),
    };
  }

  /**
   * Applies strictly bounded reflection drive shifts (`[-0.08, +0.08]` per drive)
   * so LLM reflection gently nudges Mi's mood without jarring jumps.
   */
  public nudgeDrives(deltas: Partial<WorkerHomeostaticDrives>): BrainWorkerSnapshot {
    const MAX_SHIFT = 0.08;
    const clampDelta = (v: number | undefined): number => {
      if (typeof v !== 'number' || !Number.isFinite(v)) return 0;
      return Math.max(-MAX_SHIFT, Math.min(MAX_SHIFT, v));
    };
    const clamp01 = (v: number): number => Math.max(0, Math.min(1, v));

    this.drives.loneliness = clamp01(this.drives.loneliness + clampDelta(deltas.loneliness));
    this.drives.warmth = clamp01(this.drives.warmth + clampDelta(deltas.warmth));
    this.drives.curiosity = clamp01(this.drives.curiosity + clampDelta(deltas.curiosity));
    this.drives.playfulness = clamp01(this.drives.playfulness + clampDelta(deltas.playfulness));
    this.drives.energy = clamp01(this.drives.energy + clampDelta(deltas.energy));
    this.drives.trust = clamp01(this.drives.trust + clampDelta(deltas.trust));
    this.drives.grudge = clamp01(this.drives.grudge + clampDelta(deltas.grudge));
    return this.getSnapshot();
  }
}

/**
 * Pure request dispatcher shared by both the Web Worker thread and unit tests.
 */
export function handleBrainWorkerRequest(
  kernel: MiBrainWorkerKernel,
  req: BrainWorkerRequest,
): BrainWorkerResponse {
  switch (req.type) {
    case 'ping':
      return { id: req.id, type: 'pong', snapshot: kernel.getSnapshot() };
    case 'tick':
      return {
        id: req.id,
        type: 'snapshot',
        snapshot: kernel.stepHomeostasis(req.dtSec, req.pulse),
      };
    case 'sync_pulse':
      kernel.syncPulse(req.pulse);
      return { id: req.id, type: 'snapshot', snapshot: kernel.getSnapshot() };
    case 'sync_memories':
      kernel.syncMemories(req.records);
      return { id: req.id, type: 'snapshot', snapshot: kernel.getSnapshot() };
    case 'process_event': {
      const res = kernel.processEvent({
        text: req.text,
        valenceHint: req.valenceHint,
        arousalHint: req.arousalHint,
        pulse: req.pulse,
        topK: req.topK,
      });
      return {
        id: req.id,
        type: 'query_result',
        hits: res.hits,
        formattedHeader: res.formattedHeader,
        snapshot: res.snapshot,
      };
    }
    case 'query_memories': {
      const res = kernel.queryMemories(req.query, req.topK, req.nowMs);
      return {
        id: req.id,
        type: 'query_result',
        hits: res.hits,
        formattedHeader: res.formattedHeader,
        snapshot: res.snapshot,
      };
    }
    case 'apply_plasticity':
      return {
        id: req.id,
        type: 'snapshot',
        snapshot: kernel.applyPlasticity(req.reward, req.reason),
      };
    case 'consolidate_dreams': {
      const res = kernel.consolidateDreams(req.nowMs);
      return {
        id: req.id,
        type: 'dream_result',
        result: res.result,
        snapshot: res.snapshot,
      };
    }
    case 'nudge_drives':
      return {
        id: req.id,
        type: 'snapshot',
        snapshot: kernel.nudgeDrives(req.deltas),
      };
  }
}
