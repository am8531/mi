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

// ---------------------------------------------------------------------------
// Sci-Fi Holographic 3D Neural Core & Biometric Telemetry Pure Math
// ---------------------------------------------------------------------------

export interface ProjectedPoint3D {
  sx: number;
  sy: number;
  depth: number;
  scale: number;
}

export interface CorticalNode3DSpec {
  id: ObservatoryNodeId;
  code: string;
  label: string;
  sublabel: string;
  /** Base 3D orbital vector in normalized unit-radius space */
  x: number;
  y: number;
  z: number;
  orbitPhase: number;
  orbitBob: number;
  radius: number;
  accent: string;
}

export interface IcosahedronGeometry {
  vertices: ReadonlyArray<readonly [number, number, number]>;
  edges: ReadonlyArray<readonly [number, number]>;
}

/**
 * Generates exact unit-sphere icosahedron vertices (12) and unique edges (30)
 * for the rotating 3D wireframe Active Inference Core.
 */
export function createIcosahedronGeometry(): IcosahedronGeometry {
  const phi = (1 + Math.sqrt(5)) / 2;
  const raw: Array<[number, number, number]> = [
    [-1, phi, 0],
    [1, phi, 0],
    [-1, -phi, 0],
    [1, -phi, 0],
    [0, -1, phi],
    [0, 1, phi],
    [0, -1, -phi],
    [0, 1, -phi],
    [phi, 0, -1],
    [phi, 0, 1],
    [-phi, 0, -1],
    [-phi, 0, 1],
  ];

  const vertices = raw.map(([x, y, z]) => {
    const len = Math.hypot(x, y, z) || 1;
    return [x / len, y / len, z / len] as const;
  });

  // Edge length on unit icosahedron is 2 / sqrt(1 + phi^2) ≈ 1.05146
  const edgeThreshold = 1.15;
  const edges: Array<readonly [number, number]> = [];
  for (let i = 0; i < vertices.length; i++) {
    for (let j = i + 1; j < vertices.length; j++) {
      const dx = vertices[i][0] - vertices[j][0];
      const dy = vertices[i][1] - vertices[j][1];
      const dz = vertices[i][2] - vertices[j][2];
      if (Math.hypot(dx, dy, dz) < edgeThreshold) {
        edges.push([i, j] as const);
      }
    }
  }

  return { vertices, edges };
}

/**
 * 5 orbiting cortical nodes arranged around the central Active Inference Core in 3D space.
 */
export const CORTICAL_NODES_3D: ReadonlyArray<CorticalNode3DSpec> = [
  {
    id: 'ears',
    code: 'CH-01',
    label: 'AUDITORY / EARS',
    sublabel: 'TEXT · SLOT 2',
    x: -1.36,
    y: -0.58,
    z: 0.38,
    orbitPhase: 0.2,
    orbitBob: 0.06,
    radius: 12.5,
    accent: '#38BDF8',
  },
  {
    id: 'eyes',
    code: 'CH-02',
    label: "MIND'S EYE",
    sublabel: 'POV · 768-D',
    x: -1.24,
    y: 0.64,
    z: 0.62,
    orbitPhase: 1.4,
    orbitBob: 0.07,
    radius: 12.5,
    accent: '#22D3EE',
  },
  {
    id: 'memory',
    code: 'CH-03',
    label: 'HIPPOCAMPUS',
    sublabel: 'ENGRAMS',
    x: 0.06,
    y: -1.12,
    z: -0.52,
    orbitPhase: 2.6,
    orbitBob: 0.06,
    radius: 12,
    accent: '#A78BFA',
  },
  {
    id: 'moe',
    code: 'CH-04',
    label: 'MOE REACTOR',
    sublabel: '12-GATE STATE',
    x: 0.14,
    y: 1.06,
    z: -0.42,
    orbitPhase: 3.9,
    orbitBob: 0.06,
    radius: 12.5,
    accent: '#F472B6',
  },
  {
    id: 'voice',
    code: 'CH-05',
    label: 'MOTOR & VOICE',
    sublabel: 'SLOT 1 · RIG',
    x: 1.38,
    y: 0.62,
    z: 0.45,
    orbitPhase: 5.1,
    orbitBob: 0.06,
    radius: 13,
    accent: '#818CF8',
  },
];

export const CORTICAL_SYNAPSE_EDGES: ReadonlyArray<ConstellationEdgeSpec> = [
  { id: 'ears-inference', from: 'ears', to: 'inference', curveBias: -0.22 },
  { id: 'eyes-inference', from: 'eyes', to: 'inference', curveBias: 0.22 },
  { id: 'memory-inference', from: 'memory', to: 'inference', curveBias: 0.16 },
  { id: 'inference-moe', from: 'inference', to: 'moe', curveBias: -0.18 },
  { id: 'inference-voice', from: 'inference', to: 'voice', curveBias: -0.14 },
  { id: 'ears-memory', from: 'ears', to: 'memory', curveBias: -0.24 },
  { id: 'eyes-memory', from: 'eyes', to: 'memory', curveBias: -0.2 },
  { id: 'moe-voice', from: 'moe', to: 'voice', curveBias: 0.24 },
  { id: 'memory-voice', from: 'memory', to: 'voice', curveBias: -0.22 },
];

export const MOE_REACTOR_COLORS: ReadonlyArray<string> = [
  '#38BDF8', // 0: Playful (Sky Cyan)
  '#A78BFA', // 1: Shy (Violet)
  '#818CF8', // 2: Lonely (Indigo)
  '#F472B6', // 3: Mischievous (Magenta)
  '#60A5FA', // 4: Dreamy (Cobalt)
  '#FBBF24', // 5: Quirky (Amber)
  '#FB7185', // 6: Tender (Rose)
  '#F59E0B', // 7: Proud (Gold)
  '#22D3EE', // 8: Curious (Aqua)
  '#F87171', // 9: Stubborn (Coral Red)
  '#C084FC', // 10: Awe (Orchid)
  '#34D399', // 11: Serene (Emerald)
];

/**
 * Rotates a 3D point by (yaw around Y, pitch around X) and projects it to 2D canvas
 * coordinates, writing directly into `out` for zero per-frame allocations.
 */
export function projectPoint3D(
  x: number,
  y: number,
  z: number,
  yaw: number,
  pitch: number,
  cx: number,
  cy: number,
  focal: number,
  scale: number,
  out: ProjectedPoint3D,
): ProjectedPoint3D {
  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);
  const rx = x * cosY - z * sinY;
  const rz1 = x * sinY + z * cosY;

  const cosP = Math.cos(pitch);
  const sinP = Math.sin(pitch);
  const ry = y * cosP - rz1 * sinP;
  const rz = y * sinP + rz1 * cosP;

  const denom = Math.max(0.45, focal - rz);
  const persp = focal / denom;

  out.sx = cx + rx * scale * persp;
  out.sy = cy + ry * scale * persp;
  out.depth = rz;
  out.scale = persp;
  return out;
}

/**
 * Computes two cubic-Bezier control points curving organically away from the chord
 * between p0 and p3, writing into pre-allocated scratch points.
 */
export function computeCubicSynapseControls(
  p0: Point2D,
  p3: Point2D,
  curveBias: number,
  scale: number,
  outCp1: Point2D,
  outCp2: Point2D,
): void {
  const dx = p3.x - p0.x;
  const dy = p3.y - p0.y;
  const len = Math.hypot(dx, dy) || 1;
  const nx = -dy / len;
  const ny = dx / len;
  const offset = curveBias * scale;

  outCp1.x = p0.x + dx * 0.33 + nx * offset;
  outCp1.y = p0.y + dy * 0.33 + ny * offset;
  outCp2.x = p0.x + dx * 0.67 + nx * offset * 0.85;
  outCp2.y = p0.y + dy * 0.67 + ny * offset * 0.85;
}

/**
 * Evaluates a cubic Bezier curve at parameter t in [0, 1], writing into `out`.
 */
export function sampleCubicBezier(
  p0: Point2D,
  cp1: Point2D,
  cp2: Point2D,
  p3: Point2D,
  t: number,
  out: Point2D,
): Point2D {
  const ct = Math.max(0, Math.min(1, t));
  const inv = 1 - ct;
  const inv2 = inv * inv;
  const ct2 = ct * ct;
  const b0 = inv2 * inv;
  const b1 = 3 * inv2 * ct;
  const b2 = 3 * inv * ct2;
  const b3 = ct2 * ct;
  out.x = b0 * p0.x + b1 * cp1.x + b2 * cp2.x + b3 * p3.x;
  out.y = b0 * p0.y + b1 * cp1.y + b2 * cp2.y + b3 * p3.y;
  return out;
}

/**
 * Downsamples a high-dimensional embedding vector (e.g., 768-dim) into normalized
 * `[-1, +1]` spectrum bins in-place.
 */
export function downsampleEmbeddingToSpectrum(
  vec: ArrayLike<number>,
  outBins: Float32Array,
): Float32Array {
  const bins = outBins.length;
  const len = vec.length;
  if (bins === 0) return outBins;
  if (len === 0) {
    outBins.fill(0);
    return outBins;
  }

  const stride = len / bins;
  let peak = 0.0001;
  for (let i = 0; i < bins; i++) {
    const start = Math.floor(i * stride);
    const end = Math.max(start + 1, Math.min(len, Math.floor((i + 1) * stride)));
    let sum = 0;
    for (let j = start; j < end; j++) {
      const v = vec[j];
      if (Number.isFinite(v)) sum += v;
    }
    const avg = sum / (end - start);
    outBins[i] = avg;
    const abs = Math.abs(avg);
    if (abs > peak) peak = abs;
  }

  const invPeak = 1 / peak;
  for (let i = 0; i < bins; i++) {
    outBins[i] = Math.max(-1, Math.min(1, outBins[i] * invPeak));
  }
  return outBins;
}

export type TacticalLandmarkStatus = 'LOCKED' | 'UPDATING' | 'ANOMALY';

export function formatLandmarkTacticalStatus(
  status: NamedLandmarkExpectation['status'],
): TacticalLandmarkStatus {
  if (status === 'surprised') return 'ANOMALY';
  if (status === 'updating') return 'UPDATING';
  return 'LOCKED';
}

