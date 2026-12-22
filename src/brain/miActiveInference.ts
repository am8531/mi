/**
 * Active Inference Engine (Prediction-Error Curiosity & World Expectations)
 * -----------------------------------------------------------------------
 * Maintains a lightweight per-location / per-object expected world model (e_hat_t)
 * persisted in IndexedDB (`mi_world_expectations`).
 *
 * On every visual glance or canvas inspection:
 *  1. Predicts the expected visual embedding from the stored target prior + last action/view context:
 *       expectedNext = normalize(0.75 * targetPrior + 0.25 * lastEmbedding)
 *  2. Computes Free-Energy Surprise Proxy:
 *       - Unseen target -> initial epistemic surprise ~0.65 (65%)
 *       - Seen target -> rawError = 1 - dot(e_t, expected_k), minus adaptive noise floor (~0.08),
 *         mapped smoothly to 0..100% (`surprisePct`)
 *  3. Updates Mi's internal belief via Bayesian exponential moving average:
 *       - Standard observation: expected_k = normalize(0.72 * expected_k + 0.28 * e_t)
 *       - User-taught verification: expected_k = normalize(0.55 * expected_k + 0.45 * e_t)
 *  4. Emits epistemic investigation triggers (`surprisePct >= 42%`, 25s per-target cooldown),
 *     Active Learning handoff (`confidence < 0.52`), and grounded LLM surprise context (`>= 30%`).
 */

import { useSyncExternalStore } from 'react';
import { miConfigRef } from '../config/miTuneConfig';

export const ACTIVE_INFERENCE_DB_NAME = 'mi_active_inference_db';
export const ACTIVE_INFERENCE_STORE = 'mi_world_expectations';
export const ACTIVE_INFERENCE_DB_VERSION = 1;

export const SURPRISE_HISTORY_LIMIT = 20;
export const DEFAULT_NOISE_FLOOR = 0.08;
export const UNSEEN_SURPRISE_PCT = 65;
export const SURPRISE_INVESTIGATE_THRESHOLD = 42;
export const SURPRISE_DELTA_THRESHOLD = 45;
export const SURPRISE_LLM_CONTEXT_THRESHOLD = 30;
export const SURPRISE_ASK_CONFIDENCE_THRESHOLD = 0.52;
export const SURPRISE_INVESTIGATE_COOLDOWN_MS = 25_000;
export const SURPRISE_CONTEXT_TTL_MS = 60_000;

export const CANONICAL_TARGETS = [
  'easel',
  'ground',
  'carousel',
  'bench',
  'gazebo',
  'puddle',
  'garden',
  'tree',
  'ball',
  'mailbox',
  'streetlamp',
  'clearing',
  'mirror',
  'lantern',
  'shell_cups',
  'tictactoe',
  'pine_tree',
  'blocks',
] as const;

export type CanonicalExpectationTarget = (typeof CANONICAL_TARGETS)[number];

export interface StoredWorldExpectation {
  target: string;
  encoderId: string;
  vector: number[]; // L2-normalized expected embedding
  noiseFloor: number;
  observationCount: number;
  lastSurprisePct: number;
  lastLabel: string;
  updatedAt: number;
}

export interface WorldExpectationSummary {
  target: string;
  displayName: string;
  encoderId: string;
  observationCount: number;
  lastSurprisePct: number;
  lastLabel: string;
  updatedAt: number;
  status: 'familiar' | 'updating' | 'surprised';
}

export interface SurpriseSample {
  ts: number;
  target: string;
  surprisePct: number;
  rawError: number;
  isUnseen: boolean;
  label: string;
}

export interface ActiveInferenceObservationInput {
  target: string;
  embedding: ArrayLike<number> | null;
  confidence?: number;
  label?: string;
  encoderId?: string;
  isUserTaught?: boolean;
  worldPos?: { x: number; z: number } | null;
  nowMs?: number;
}

export interface ActiveInferenceObservationResult {
  target: string;
  displayName: string;
  surprisePct: number;
  rawError: number;
  isUnseen: boolean;
  curiosityDelta: number;
  shouldInvestigate: boolean;
  shouldAskUser: boolean;
  thoughtText: string | null;
  changeDelta: string | null;
  llmContextLine: string | null;
}

export interface ActiveInferenceSnapshot {
  currentSurprisePct: number;
  currentTarget: string;
  currentTargetLabel: string;
  currentStatus: 'calm' | 'curious' | 'surprised';
  currentIsUnseen: boolean;
  lastObservedAt: number;
  lastSeenLabel: string;
  lastChangeDelta: string | null;
  lastChangeDeltaAt: number;
  history: SurpriseSample[];
  expectations: WorldExpectationSummary[];
  learnedTargetCount: number;
  lastInvestigationTarget: string | null;
  lastInvestigationAt: number;
}

const TARGET_DISPLAY_NAMES: Record<string, string> = {
  easel: 'easel',
  ground: 'sketch floor',
  carousel: 'carousel',
  bench: 'bench',
  gazebo: 'gazebo',
  puddle: 'puddle',
  garden: 'garden',
  tree: 'tree',
  ball: 'ball',
  mailbox: 'mailbox',
  streetlamp: 'streetlamp',
  clearing: 'clearing',
  mirror: 'mirror',
  lantern: 'warm lantern',
  shell_cups: 'three cups',
  tictactoe: 'tic-tac-toe grid',
  pine_tree: 'winter pine tree',
  blocks: 'wooden blocks',
};

const LANDMARK_WORLD_COORDS: ReadonlyArray<{ target: CanonicalExpectationTarget; x: number; z: number }> = [
  { target: 'easel', x: -3.85, z: -2.1 },
  { target: 'ground', x: 0, z: 0.3 },
  { target: 'carousel', x: -4.35, z: 1.35 },
  { target: 'bench', x: 4.55, z: -3.55 },
  { target: 'mailbox', x: 5.2, z: -0.5 },
  { target: 'puddle', x: 3.4, z: 2.2 },
  { target: 'garden', x: -1.6, z: 4.1 },
  { target: 'tree', x: -3.6, z: -5.2 },
  { target: 'streetlamp', x: 3.8, z: -5.0 },
];

export function resolveNearestLandmarkFromPos(
  worldPos?: { x: number; z: number } | null,
): CanonicalExpectationTarget {
  if (!worldPos || !Number.isFinite(worldPos.x) || !Number.isFinite(worldPos.z)) {
    return 'clearing';
  }
  let bestTarget: CanonicalExpectationTarget = 'clearing';
  let bestDist = 3.25;
  for (const lm of LANDMARK_WORLD_COORDS) {
    const d = Math.hypot(worldPos.x - lm.x, worldPos.z - lm.z);
    if (d < bestDist) {
      bestDist = d;
      bestTarget = lm.target;
    }
  }
  return bestTarget;
}

export function formatExpectationTargetName(target: string): string {
  if (TARGET_DISPLAY_NAMES[target]) return TARGET_DISPLAY_NAMES[target];
  if (target.startsWith('sector_')) {
    const parts = target.slice('sector_'.length).split('_').map(Number);
    if (parts.length >= 2 && Number.isFinite(parts[0]) && Number.isFinite(parts[1])) {
      const resolved = resolveNearestLandmarkFromPos({ x: parts[0] * 2, z: parts[1] * 2 });
      return TARGET_DISPLAY_NAMES[resolved] ?? 'clearing';
    }
    return 'clearing';
  }
  return target.replace(/_/g, ' ');
}

export function canonicalizeSurpriseTarget(
  rawTarget?: string | null,
  worldPos?: { x: number; z: number } | null,
): CanonicalExpectationTarget {
  const s = (rawTarget ?? '').trim().toLowerCase();
  if (s.includes('mirror') || s.includes('reflection')) return 'mirror';
  if (s.includes('shell') || s.includes('cups')) return 'shell_cups';
  if (s.includes('tictactoe') || s.includes('tic_tac_toe') || s.includes('grid')) return 'tictactoe';
  if (s.includes('pine')) return 'pine_tree';
  if (s.includes('block')) return 'blocks';
  if (s.includes('floor') || s.includes('ground')) return 'ground';
  if (s.includes('easel') || s.includes('canvas') || s.includes('board') || s.includes('sketch')) {
    return 'easel';
  }
  if (s.includes('carousel') || s.includes('music_box') || s.includes('musicbox')) return 'carousel';
  if (s.includes('bench') || s.includes('seat')) return 'bench';
  if (s.includes('gazebo') || s.includes('pavilion')) return 'gazebo';
  if (s.includes('lamp') || s.includes('lantern') || s.includes('light')) return 'streetlamp';
  if (s.includes('puddle') || s.includes('boat') || s.includes('pond') || s.includes('water')) return 'puddle';
  if (s.includes('garden') || s.includes('flower') || s.includes('sprout') || s.includes('plant')) return 'garden';
  if (s.includes('tree') || s.includes('chime') || s.includes('sakura')) return 'tree';
  if (s.includes('ball')) return 'ball';
  if (s.includes('mail') || s.includes('letter') || s.includes('post')) return 'mailbox';
  if (s === 'clearing') return 'clearing';
  if (s.startsWith('sector_')) {
    const parts = s.slice('sector_'.length).split('_').map(Number);
    if (parts.length >= 2 && Number.isFinite(parts[0]) && Number.isFinite(parts[1])) {
      return resolveNearestLandmarkFromPos({ x: parts[0] * 2, z: parts[1] * 2 });
    }
    return 'clearing';
  }

  if (worldPos && Number.isFinite(worldPos.x) && Number.isFinite(worldPos.z)) {
    return resolveNearestLandmarkFromPos(worldPos);
  }
  return 'clearing';
}

/**
 * Generates a crisp 1-line `change: ...` delta string whenever genuine surprise spikes (>= 45%).
 */
export function formatSurpriseChangeDelta(params: {
  target: string;
  label?: string | null;
  prevLabel?: string | null;
  isUnseen?: boolean;
}): string {
  const display = formatExpectationTargetName(params.target);
  const label = (params.label ?? '').trim().toLowerCase();
  const prev = (params.prevLabel ?? '').trim().toLowerCase();

  if (params.target === 'easel') {
    if (label && label !== 'blank easel' && label !== 'blank' && label !== prev) {
      return `change: new ${label} sketch on easel`;
    }
    return 'change: new sketch on easel';
  }
  if (params.target === 'ground') {
    if (label && label !== 'blank' && label !== 'blank paper' && label !== prev) {
      return `change: new ${label} on sketch floor`;
    }
    return 'change: new sketch on sketch floor';
  }
  if (params.isUnseen) {
    return label ? `change: spotted ${label} by ${display}` : `change: first close look at ${display}`;
  }
  if (label && label !== prev) {
    return `change: ${display} now looks like ${label}`;
  }
  return `change: something shifted near ${display}`;
}

export function normalizeVectorSafe(raw: ArrayLike<number>): Float32Array | null {
  if (!raw || raw.length === 0) return null;
  const out = new Float32Array(raw.length);
  let sumSq = 0;
  for (let i = 0; i < raw.length; i++) {
    const v = Number(raw[i]);
    if (!Number.isFinite(v)) return null;
    out[i] = v;
    sumSq += v * v;
  }
  if (!Number.isFinite(sumSq) || sumSq <= 1e-10) return null;
  const inv = 1 / Math.sqrt(sumSq);
  for (let i = 0; i < out.length; i++) out[i] *= inv;
  return out;
}

export function dotUnitVectors(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = Math.min(a.length, b.length);
  if (n === 0) return 0;
  let dot = 0;
  for (let i = 0; i < n; i++) {
    const av = Number(a[i]);
    const bv = Number(b[i]);
    if (Number.isFinite(av) && Number.isFinite(bv)) {
      dot += av * bv;
    }
  }
  return Math.max(-1, Math.min(1, dot));
}

/**
 * Online action-conditioned residual predictor:
 *   expectedNext = normalize(0.75 * targetPrior + 0.25 * lastEmbedding)
 */
export function predictExpectedEmbedding(
  targetPrior: Float32Array,
  lastEmbedding: Float32Array | null,
): Float32Array {
  if (!lastEmbedding || lastEmbedding.length !== targetPrior.length) {
    return new Float32Array(targetPrior);
  }
  const blended = new Float32Array(targetPrior.length);
  for (let i = 0; i < targetPrior.length; i++) {
    blended[i] = 0.75 * targetPrior[i] + 0.25 * lastEmbedding[i];
  }
  return normalizeVectorSafe(blended) ?? new Float32Array(targetPrior);
}

/**
 * Bayesian belief update:
 *   - Passive glance: 0.64 * prior + 0.36 * observed (converges familiar spots < 20% within 3 glances)
 *   - User-taught verification: 0.55 * prior + 0.45 * observed
 */
export function updateExpectationVector(
  prior: Float32Array,
  observed: Float32Array,
  fastLearn = false,
): Float32Array {
  const n = Math.min(prior.length, observed.length);
  const wPrior = fastLearn ? 0.55 : 0.64;
  const wObs = fastLearn ? 0.45 : 0.36;
  const next = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    next[i] = wPrior * prior[i] + wObs * observed[i];
  }
  return normalizeVectorSafe(next) ?? new Float32Array(observed.subarray(0, n));
}

/**
 * Computes free-energy surprise proxy in [0, 100].
 * - Unseen target -> 65% initial epistemic surprise.
 * - Seen target -> rawError = 1 - dot(e_t, expected_k); subtract adaptive noise floor (~0.08),
 *   then apply a smooth curve so minor camera jitter stays near 0-12%, subtle changes read 25-45%,
 *   and an orthogonal / dramatically changed drawing peaks at 65-95%.
 */
export function computeSurpriseMetrics(
  observed: Float32Array,
  expected: Float32Array | null,
  isUnseen: boolean,
  noiseFloor = DEFAULT_NOISE_FLOOR,
): { rawError: number; surprisePct: number; isUnseen: boolean } {
  if (isUnseen || !expected) {
    return {
      rawError: 0.65,
      surprisePct: UNSEEN_SURPRISE_PCT,
      isUnseen: true,
    };
  }
  const cos = dotUnitVectors(observed, expected);
  const rawError = Math.max(0, Math.min(2, 1 - cos));
  const floor = Math.max(0.03, Math.min(0.2, noiseFloor));
  const netError = Math.max(0, rawError - floor);
  // Smooth saturating map: netError ~0.0 -> 0%, ~0.25 -> 35%, ~0.55 -> 64%, ~0.92 -> 86%, ~1.3+ -> 98%
  const normalized = Math.min(1, netError / 0.88);
  const shaped = Math.pow(normalized, 0.88);
  const surprisePct = Math.max(0, Math.min(100, Math.round(shaped * 100)));
  return {
    rawError: Number(rawError.toFixed(4)),
    surprisePct,
    isUnseen: false,
  };
}

export function formatSurpriseContextForLlm(
  snapshot: Pick<
    ActiveInferenceSnapshot,
    'currentSurprisePct' | 'currentTargetLabel' | 'currentIsUnseen' | 'lastObservedAt' | 'lastSeenLabel'
  >,
  nowMs = Date.now(),
): string | null {
  if (snapshot.currentSurprisePct < SURPRISE_LLM_CONTEXT_THRESHOLD) return null;
  if (snapshot.lastObservedAt > 0 && nowMs - snapshot.lastObservedAt > SURPRISE_CONTEXT_TTL_MS) {
    return null;
  }
  const targetName = snapshot.currentTargetLabel || 'scene';
  if (snapshot.currentIsUnseen) {
    return `Surprise: ${snapshot.currentSurprisePct}% (${targetName} is new to Mi's visual memory)`;
  }
  const detail = snapshot.lastSeenLabel ? ` — now looks like ${snapshot.lastSeenLabel}` : '';
  return `Surprise: ${snapshot.currentSurprisePct}% (${targetName} changed from prior memory${detail})`;
}

function buildSurpriseThought(
  targetDisplay: string,
  surprisePct: number,
  isUnseen: boolean,
  label: string,
  shouldAskUser: boolean,
): string {
  const cleanLabel = label.trim();
  if (isUnseen) {
    return `[SURPRISE ${surprisePct}%] First close look at the ${targetDisplay} — saving a fresh memory of what it looks like!`;
  }
  if (shouldAskUser) {
    return `[SURPRISE ${surprisePct}%] The ${targetDisplay} looks completely different than I remembered! What is this new thing?`;
  }
  if (cleanLabel) {
    return `[SURPRISE ${surprisePct}%] The ${targetDisplay} changed from my memory — it looks like ${cleanLabel} now!`;
  }
  return `[SURPRISE ${surprisePct}%] The ${targetDisplay} looks completely different than I remembered!`;
}

function openActiveInferenceDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(ACTIVE_INFERENCE_DB_NAME, ACTIVE_INFERENCE_DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(ACTIVE_INFERENCE_STORE)) {
          db.createObjectStore(ACTIVE_INFERENCE_STORE, { keyPath: 'target' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export class MiActiveInferenceEngine {
  private expectations = new Map<
    string,
    {
      target: string;
      encoderId: string;
      vector: Float32Array;
      noiseFloor: number;
      observationCount: number;
      lastSurprisePct: number;
      lastLabel: string;
      updatedAt: number;
    }
  >();
  private lastEmbedding: Float32Array | null = null;
  private lastEmbeddingTarget = '';
  private lastEmbeddingEncoderId = '';
  private history: SurpriseSample[] = [];
  private targetCooldownUntil = new Map<string, number>();

  private currentSurprisePct = 0;
  private currentTarget = 'easel';
  private currentIsUnseen = false;
  private lastObservedAt = 0;
  private lastSeenLabel = '';
  private lastChangeDelta: string | null = null;
  private lastChangeDeltaAt = 0;
  private lastInvestigationTarget: string | null = null;
  private lastInvestigationAt = 0;

  private hydrated = false;
  private dirtyTargets = new Set<string>();
  private saveTimer: ReturnType<typeof setTimeout> | null = null;
  private listeners = new Set<() => void>();
  private snapshotCache: ActiveInferenceSnapshot | null = null;

  public subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  private emit(): void {
    const expectations: WorldExpectationSummary[] = [...this.expectations.values()]
      .sort((a, b) => b.updatedAt - a.updatedAt)
      .map((e) => ({
        target: e.target,
        displayName: formatExpectationTargetName(e.target),
        encoderId: e.encoderId,
        observationCount: e.observationCount,
        lastSurprisePct: e.lastSurprisePct,
        lastLabel: e.lastLabel,
        updatedAt: e.updatedAt,
        status:
          e.lastSurprisePct >= SURPRISE_INVESTIGATE_THRESHOLD
            ? 'surprised'
            : e.lastSurprisePct >= 20
              ? 'updating'
              : 'familiar',
      }));

    this.snapshotCache = {
      currentSurprisePct: this.currentSurprisePct,
      currentTarget: this.currentTarget,
      currentTargetLabel: formatExpectationTargetName(this.currentTarget),
      currentStatus:
        this.currentSurprisePct >= SURPRISE_INVESTIGATE_THRESHOLD
          ? 'surprised'
          : this.currentSurprisePct >= 20
            ? 'curious'
            : 'calm',
      currentIsUnseen: this.currentIsUnseen,
      lastObservedAt: this.lastObservedAt,
      lastSeenLabel: this.lastSeenLabel,
      lastChangeDelta: this.lastChangeDelta,
      lastChangeDeltaAt: this.lastChangeDeltaAt,
      history: this.history.map((s) => ({ ...s })),
      expectations,
      learnedTargetCount: expectations.length,
      lastInvestigationTarget: this.lastInvestigationTarget,
      lastInvestigationAt: this.lastInvestigationAt,
    };
    this.listeners.forEach((fn) => fn());
  }

  public getSnapshot(): ActiveInferenceSnapshot {
    if (!this.snapshotCache) this.emit();
    return this.snapshotCache!;
  }

  public async hydrate(): Promise<void> {
    if (this.hydrated) return;
    this.hydrated = true;
    const db = await openActiveInferenceDb();
    if (!db) return;
    try {
      const records = await new Promise<StoredWorldExpectation[]>((resolve) => {
        const tx = db.transaction(ACTIVE_INFERENCE_STORE, 'readonly');
        const store = tx.objectStore(ACTIVE_INFERENCE_STORE);
        const req = store.getAll();
        req.onsuccess = () =>
          resolve(Array.isArray(req.result) ? (req.result as StoredWorldExpectation[]) : []);
        req.onerror = () => resolve([]);
      });
      for (const rec of records) {
        if (!rec?.target || !Array.isArray(rec.vector) || rec.vector.length === 0) continue;
        const vec = normalizeVectorSafe(rec.vector);
        if (!vec) continue;
        // Migrate any legacy persisted `sector_*` target into its clean named landmark
        const cleanTarget = canonicalizeSurpriseTarget(rec.target);
        const prev = this.expectations.get(cleanTarget);
        const recUpdatedAt = Number(rec.updatedAt) || Date.now();
        if (prev && prev.updatedAt > recUpdatedAt) continue;
        this.expectations.set(cleanTarget, {
          target: cleanTarget,
          encoderId: String(rec.encoderId || 'fallback'),
          vector: vec,
          noiseFloor: Number.isFinite(rec.noiseFloor) ? rec.noiseFloor : DEFAULT_NOISE_FLOOR,
          observationCount: Math.max(1, Number(rec.observationCount) || 1),
          lastSurprisePct: Math.max(0, Math.min(100, Number(rec.lastSurprisePct) || 0)),
          lastLabel: String(rec.lastLabel || ''),
          updatedAt: recUpdatedAt,
        });
      }
      this.emit();
    } finally {
      db.close();
    }
  }

  private schedulePersist(target: string): void {
    this.dirtyTargets.add(target);
    if (typeof window === 'undefined' || typeof indexedDB === 'undefined') return;
    if (this.saveTimer) return;
    this.saveTimer = setTimeout(() => {
      this.saveTimer = null;
      void this.flushToIndexedDb();
    }, 60_000);
  }

  public async flushToIndexedDb(): Promise<void> {
    if (this.saveTimer) {
      clearTimeout(this.saveTimer);
      this.saveTimer = null;
    }
    if (this.dirtyTargets.size === 0) return;
    const toSave = [...this.dirtyTargets];
    this.dirtyTargets.clear();
    const db = await openActiveInferenceDb();
    if (!db) return;
    try {
      await new Promise<void>((resolve) => {
        const tx = db.transaction(ACTIVE_INFERENCE_STORE, 'readwrite');
        const store = tx.objectStore(ACTIVE_INFERENCE_STORE);
        for (const target of toSave) {
          const item = this.expectations.get(target);
          if (!item) continue;
          const record: StoredWorldExpectation = {
            target: item.target,
            encoderId: item.encoderId,
            vector: Array.from(item.vector),
            noiseFloor: item.noiseFloor,
            observationCount: item.observationCount,
            lastSurprisePct: item.lastSurprisePct,
            lastLabel: item.lastLabel,
            updatedAt: item.updatedAt,
          };
          store.put(record);
        }
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      });
    } finally {
      db.close();
    }
  }

  /**
   * Observe a live visual glance or canvas inspection, compute Free-Energy surprise,
   * update the Bayesian expectation prior, and decide epistemic investigation triggers.
   */
  public observe(input: ActiveInferenceObservationInput): ActiveInferenceObservationResult {
    const nowMs = input.nowMs ?? Date.now();
    const target = canonicalizeSurpriseTarget(input.target, input.worldPos);
    const displayName = formatExpectationTargetName(target);
    const encoderId = input.encoderId || 'fallback';
    const cleanLabel = (input.label ?? '').trim();
    const confidence = Number.isFinite(input.confidence) ? Number(input.confidence) : 0.6;

    const observed = input.embedding ? normalizeVectorSafe(input.embedding) : null;
    if (!observed) {
      return {
        target,
        displayName,
        surprisePct: this.currentSurprisePct,
        rawError: 0,
        isUnseen: false,
        curiosityDelta: 0,
        shouldInvestigate: false,
        shouldAskUser: false,
        thoughtText: null,
        changeDelta: this.getActiveChangeDelta(nowMs),
        llmContextLine: this.formatSurpriseContextForLlm(nowMs),
      };
    }

    const existing = this.expectations.get(target);
    const sameEncoder =
      Boolean(existing) &&
      existing!.encoderId === encoderId &&
      existing!.vector.length === observed.length;
    const isUnseen = !sameEncoder;

    // Only blend temporal continuity from the SAME landmark so switching gaze between
    // landmarks never injects cross-landmark surprise error (keeps familiar spots < 20%)!
    const contextEmbed =
      this.lastEmbedding &&
      this.lastEmbeddingTarget === target &&
      this.lastEmbeddingEncoderId === encoderId &&
      this.lastEmbedding.length === observed.length
        ? this.lastEmbedding
        : null;

    const predicted =
      sameEncoder && existing
        ? predictExpectedEmbedding(existing.vector, contextEmbed)
        : null;

    const brainTune = miConfigRef.current.brain;
    const noiseFloor = sameEncoder && existing ? existing.noiseFloor : DEFAULT_NOISE_FLOOR;
    const metrics = computeSurpriseMetrics(observed, predicted, isUnseen, noiseFloor);

    // Bayesian belief update scaled by live familiarityRate
    let nextVector: Float32Array;
    if (sameEncoder && existing) {
      const alpha = input.isUserTaught
        ? Math.min(0.82, Math.max(0.45, brainTune.familiarityRate * 1.45))
        : brainTune.familiarityRate;
      const blended = new Float32Array(observed.length);
      let normSq = 0;
      for (let i = 0; i < observed.length; i++) {
        const v = (1 - alpha) * existing.vector[i] + alpha * observed[i];
        blended[i] = v;
        normSq += v * v;
      }
      const inv = normSq > 1e-8 ? 1 / Math.sqrt(normSq) : 1;
      for (let i = 0; i < blended.length; i++) blended[i] *= inv;
      nextVector = blended;
    } else {
      nextVector = new Float32Array(observed);
    }

    // Adaptive noise floor decay scaled by live errorDecaySpeed
    const decayBlend = Math.min(0.45, 0.15 * brainTune.errorDecaySpeed);
    const nextNoiseFloor =
      sameEncoder && existing && metrics.rawError < 0.24
        ? Math.max(
            0.04,
            Math.min(0.18, existing.noiseFloor * (1 - decayBlend) + metrics.rawError * decayBlend),
          )
        : noiseFloor;

    const prevLabel = existing?.lastLabel || '';
    this.expectations.set(target, {
      target,
      encoderId,
      vector: nextVector,
      noiseFloor: nextNoiseFloor,
      observationCount: sameEncoder && existing ? existing.observationCount + 1 : 1,
      lastSurprisePct: metrics.surprisePct,
      lastLabel: cleanLabel || prevLabel,
      updatedAt: nowMs,
    });
    this.schedulePersist(target);

    this.lastEmbedding = new Float32Array(observed);
    this.lastEmbeddingTarget = target;
    this.lastEmbeddingEncoderId = encoderId;

    this.currentSurprisePct = metrics.surprisePct;
    this.currentTarget = target;
    this.currentIsUnseen = metrics.isUnseen;
    this.lastObservedAt = nowMs;
    this.lastSeenLabel = cleanLabel;

    let changeDelta: string | null = null;
    if (metrics.surprisePct >= SURPRISE_DELTA_THRESHOLD) {
      changeDelta = formatSurpriseChangeDelta({
        target,
        label: cleanLabel,
        prevLabel,
        isUnseen: metrics.isUnseen,
      });
      this.lastChangeDelta = changeDelta;
      this.lastChangeDeltaAt = nowMs;
    }

    this.history.push({
      ts: nowMs,
      target,
      surprisePct: metrics.surprisePct,
      rawError: metrics.rawError,
      isUnseen: metrics.isUnseen,
      label: cleanLabel,
    });
    if (this.history.length > SURPRISE_HISTORY_LIMIT) {
      this.history.splice(0, this.history.length - SURPRISE_HISTORY_LIMIT);
    }

    const investigateThreshold = brainTune.surpriseThresholdPct;
    const cooldownUntil = this.targetCooldownUntil.get(target) ?? 0;
    const canInvestigate =
      !input.isUserTaught &&
      metrics.surprisePct >= investigateThreshold &&
      nowMs >= cooldownUntil;

    let shouldInvestigate = false;
    let shouldAskUser = false;
    let thoughtText: string | null = null;

    if (canInvestigate) {
      shouldInvestigate = true;
      shouldAskUser = confidence < SURPRISE_ASK_CONFIDENCE_THRESHOLD;
      this.targetCooldownUntil.set(target, nowMs + SURPRISE_INVESTIGATE_COOLDOWN_MS);
      this.lastInvestigationTarget = target;
      this.lastInvestigationAt = nowMs;
      thoughtText = buildSurpriseThought(
        displayName,
        metrics.surprisePct,
        metrics.isUnseen,
        cleanLabel,
        shouldAskUser,
      );
    }

    // Curiosity drive delta scaled by live curiosityGain
    const rawCuriosityDelta =
      metrics.surprisePct >= investigateThreshold
        ? Math.min(0.24, (metrics.surprisePct / 100) * 0.28)
        : metrics.surprisePct >= 20
          ? 0.04
          : -0.025;
    const curiosityDelta = rawCuriosityDelta * brainTune.curiosityGain;

    this.emit();

    return {
      target,
      displayName,
      surprisePct: metrics.surprisePct,
      rawError: metrics.rawError,
      isUnseen: metrics.isUnseen,
      curiosityDelta,
      shouldInvestigate,
      shouldAskUser,
      thoughtText,
      changeDelta,
      llmContextLine: this.formatSurpriseContextForLlm(nowMs),
    };
  }

  /**
   * Records an explicit world-level change delta (e.g. "change: rain started",
   * "change: block dropped nearby", "change: new sketch on easel").
   */
  public recordWorldChangeDelta(delta: string, nowMs = Date.now()): void {
    const clean = delta.trim();
    if (!clean) return;
    this.lastChangeDelta = clean.startsWith('change:') ? clean : `change: ${clean}`;
    this.lastChangeDeltaAt = nowMs;
    this.emit();
  }

  public getActiveChangeDelta(nowMs = Date.now()): string | null {
    if (!this.lastChangeDelta) return null;
    if (this.lastChangeDeltaAt > 0 && nowMs - this.lastChangeDeltaAt > SURPRISE_CONTEXT_TTL_MS) {
      return null;
    }
    return this.lastChangeDelta;
  }

  /**
   * Fast Bayesian belief update (`0.55 / 0.45`) after the user teaches/confirms what an object/drawing is.
   */
  public recordExpectationConfirmed(
    rawTarget: string,
    embedding: ArrayLike<number> | null,
    encoderId: string,
    label?: string,
    nowMs = Date.now(),
  ): void {
    if (!embedding) return;
    this.observe({
      target: rawTarget,
      embedding,
      confidence: 0.96,
      label: label ?? '',
      encoderId,
      isUserTaught: true,
      nowMs,
    });
  }

  public formatSurpriseContextForLlm(nowMs = Date.now()): string | null {
    return formatSurpriseContextForLlm(this.getSnapshot(), nowMs);
  }

  public resetAll(): void {
    this.expectations.clear();
    this.history = [];
    this.targetCooldownUntil.clear();
    this.lastEmbedding = null;
    this.lastEmbeddingTarget = '';
    this.lastEmbeddingEncoderId = '';
    this.currentSurprisePct = 0;
    this.currentTarget = 'easel';
    this.currentIsUnseen = false;
    this.lastObservedAt = 0;
    this.lastSeenLabel = '';
    this.lastChangeDelta = null;
    this.lastChangeDeltaAt = 0;
    this.lastInvestigationTarget = null;
    this.lastInvestigationAt = 0;
    this.emit();
  }
}

export const miActiveInference = new MiActiveInferenceEngine();

export function useActiveInferenceSnapshot(): ActiveInferenceSnapshot {
  return useSyncExternalStore(
    (cb) => miActiveInference.subscribe(cb),
    () => miActiveInference.getSnapshot(),
    () => miActiveInference.getSnapshot(),
  );
}
