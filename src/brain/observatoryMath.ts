/**
 * Pure Math & Data Helpers for Mi's Living Brain Activity Observatory (`observatoryMath.ts`)
 * -----------------------------------------------------------------------------------------
 * Pure, deterministic, React-free geometry and formatting functions so both the 60 FPS
 * Canvas2D constellation and unit tests (`node:test`) share identical math.
 */

import type { WorldExpectationSummary } from './miActiveInference';

export type ObservatoryNodeId =
  | 'ears'
  | 'eyes'
  | 'inference'
  | 'memory'
  | 'moe'
  | 'voice';

export interface ConstellationNodeSpec {
  id: ObservatoryNodeId;
  label: string;
  sublabel: string;
  /** Normalized x in [0, 1] */
  nx: number;
  /** Normalized y in [0, 1] */
  ny: number;
  radius: number;
  accent: string;
}

export interface ConstellationEdgeSpec {
  id: string;
  from: ObservatoryNodeId;
  to: ObservatoryNodeId;
  /** Normalized perpendicular curve offset for organic hand-drawn Bezier filament */
  curveBias: number;
}

export interface Point2D {
  x: number;
  y: number;
}

export interface NamedLandmarkExpectation {
  key: 'easel' | 'carousel' | 'bench' | 'mailbox' | 'puddle' | 'streetlamp' | 'tree';
  displayName: string;
  status: 'familiar' | 'updating' | 'surprised';
  surprisePct: number;
  observationCount: number;
  lastLabel: string;
}

export const NAMED_LANDMARKS: ReadonlyArray<{
  key: NamedLandmarkExpectation['key'];
  displayName: string;
}> = [
  { key: 'easel', displayName: 'Easel' },
  { key: 'carousel', displayName: 'Carousel' },
  { key: 'bench', displayName: 'Bench' },
  { key: 'mailbox', displayName: 'Mailbox' },
  { key: 'puddle', displayName: 'Puddle' },
  { key: 'streetlamp', displayName: 'Streetlamp' },
  { key: 'tree', displayName: 'Tree' },
];

export const CONSTELLATION_NODES: ReadonlyArray<ConstellationNodeSpec> = [
  {
    id: 'ears',
    label: 'Ears',
    sublabel: 'Text · Slot 2',
    nx: 0.16,
    ny: 0.28,
    radius: 16,
    accent: '#4F5FA8',
  },
  {
    id: 'eyes',
    label: 'Eyes',
    sublabel: 'Live POV · Slot 2',
    nx: 0.16,
    ny: 0.72,
    radius: 16,
    accent: '#3B6E8C',
  },
  {
    id: 'inference',
    label: 'Active Inference',
    sublabel: 'Surprise Ring',
    nx: 0.49,
    ny: 0.46,
    radius: 24,
    accent: '#27315A',
  },
  {
    id: 'memory',
    label: 'Memory',
    sublabel: 'Diary & Taught',
    nx: 0.50,
    ny: 0.22,
    radius: 15,
    accent: '#8B5E3C',
  },
  {
    id: 'moe',
    label: 'Mood / MoE',
    sublabel: '6 Petals',
    nx: 0.50,
    ny: 0.77,
    radius: 16,
    accent: '#7D426C',
  },
  {
    id: 'voice',
    label: 'Voice & Body',
    sublabel: 'Slot 1 · Rig',
    nx: 0.84,
    ny: 0.46,
    radius: 18,
    accent: '#27315A',
  },
];

export const CONSTELLATION_EDGES: ReadonlyArray<ConstellationEdgeSpec> = [
  { id: 'ears-inference', from: 'ears', to: 'inference', curveBias: -0.07 },
  { id: 'eyes-inference', from: 'eyes', to: 'inference', curveBias: 0.07 },
  { id: 'ears-memory', from: 'ears', to: 'memory', curveBias: -0.05 },
  { id: 'eyes-memory', from: 'eyes', to: 'memory', curveBias: -0.09 },
  { id: 'memory-inference', from: 'memory', to: 'inference', curveBias: 0.04 },
  { id: 'inference-moe', from: 'inference', to: 'moe', curveBias: -0.04 },
  { id: 'inference-voice', from: 'inference', to: 'voice', curveBias: -0.05 },
  { id: 'memory-voice', from: 'memory', to: 'voice', curveBias: -0.07 },
  { id: 'moe-voice', from: 'moe', to: 'voice', curveBias: 0.07 },
];

export const MOE_PETAL_COLORS: ReadonlyArray<string> = [
  '#D97757', // Playful
  '#8B6EA8', // Shy
  '#5A7EA6', // Lonely
  '#C95B6E', // Mischievous
  '#6E8A9E', // Dreamy
  '#B8863B', // Quirky
];

/**
 * Computes a quadratic Bezier control point offset orthogonally from the segment midpoint.
 */
export function computeBezierControlPoint(
  p0: Point2D,
  p1: Point2D,
  curveBias: number,
  scale: number,
): Point2D {
  const mx = (p0.x + p1.x) * 0.5;
  const my = (p0.y + p1.y) * 0.5;
  const dx = p1.x - p0.x;
  const dy = p1.y - p0.y;
  const len = Math.hypot(dx, dy) || 1;
  const nx = -dy / len;
  const ny = dx / len;
  const offset = curveBias * scale;
  return {
    x: mx + nx * offset,
    y: my + ny * offset,
  };
}

/**
 * Evaluates a quadratic Bezier curve at parameter t in [0, 1].
 */
export function sampleQuadBezier(
  p0: Point2D,
  cp: Point2D,
  p1: Point2D,
  t: number,
): Point2D {
  const ct = Math.max(0, Math.min(1, t));
  const inv = 1 - ct;
  return {
    x: inv * inv * p0.x + 2 * inv * ct * cp.x + ct * ct * p1.x,
    y: inv * inv * p0.y + 2 * inv * ct * cp.y + ct * ct * p1.y,
  };
}

/**
 * Maps 2D Valence (-1..+1) × Arousal (0..1) into SVG/Canvas plot coordinates.
 */
export function mapValenceArousalToPlot(
  valence: number,
  arousal: number,
  width: number,
  height: number,
  pad = 14,
): Point2D {
  const v = Math.max(-1, Math.min(1, Number.isFinite(valence) ? valence : 0));
  const a = Math.max(0, Math.min(1, Number.isFinite(arousal) ? arousal : 0.35));
  const usableW = Math.max(1, width - pad * 2);
  const usableH = Math.max(1, height - pad * 2);
  return {
    x: pad + ((v + 1) * 0.5) * usableW,
    y: pad + (1 - a) * usableH,
  };
}

/**
 * Computes semicircular Surprise Arc Gauge geometry (0..100%) for SVG strokeDasharray.
 */
export function computeSurpriseArcGeometry(
  surprisePct: number,
  radius = 34,
): {
  clampedPct: number;
  arcLength: number;
  dashOffset: number;
  tone: 'calm' | 'curious' | 'surprised';
} {
  const clampedPct = Math.max(
    0,
    Math.min(100, Math.round(Number.isFinite(surprisePct) ? surprisePct : 0)),
  );
  const arcLength = Math.PI * radius;
  const dashOffset = arcLength * (1 - clampedPct / 100);
  const tone =
    clampedPct >= 42 ? 'surprised' : clampedPct >= 22 ? 'curious' : 'calm';
  return { clampedPct, arcLength, dashOffset, tone };
}

/**
 * Returns strictly the 7 named clearing landmarks with clean statuses (`familiar`,
 * `updating`, `surprised`) and zero raw `sector_*` coordinate strings.
 */
export function buildNamedLandmarkExpectations(
  expectations: ReadonlyArray<WorldExpectationSummary>,
): NamedLandmarkExpectation[] {
  const byTarget = new Map<string, WorldExpectationSummary>();
  for (const exp of expectations) {
    const key = exp.target.trim().toLowerCase();
    if (!key || key.startsWith('sector')) continue;
    byTarget.set(key, exp);
  }

  return NAMED_LANDMARKS.map(({ key, displayName }) => {
    const found = byTarget.get(key);
    if (!found) {
      return {
        key,
        displayName,
        status: 'familiar',
        surprisePct: 0,
        observationCount: 0,
        lastLabel: displayName.toLowerCase(),
      };
    }
    return {
      key,
      displayName,
      status: found.status,
      surprisePct: Math.max(0, Math.min(100, Math.round(found.lastSurprisePct))),
      observationCount: found.observationCount,
      lastLabel: found.lastLabel || displayName.toLowerCase(),
    };
  });
}

export const QUICK_TEACH_CHIP_TTL_MS = 8000;

/**
 * Determines whether the subtle post-drawing Quick-Teach chip should be shown.
 * Appears ONLY for 8 seconds right after finishing a drawing, and hides immediately if dismissed.
 */
export function isQuickTeachChipVisible(
  finishedAtMs: number | null,
  dismissedAtMs: number | null,
  nowMs: number,
  ttlMs = QUICK_TEACH_CHIP_TTL_MS,
): boolean {
  if (finishedAtMs === null || finishedAtMs <= 0) return false;
  if (dismissedAtMs !== null && dismissedAtMs >= finishedAtMs) return false;
  const elapsed = nowMs - finishedAtMs;
  return elapsed >= 0 && elapsed < ttlMs;
}
