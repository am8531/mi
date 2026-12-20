/**
 * Living Neural Eyes — CLIP ViT-B/32 Hybrid Visual Cortex & Few-Shot Doodle Memory
 * --------------------------------------------------------------------------------
 * Priority 1: User-Taught Visual Prototypes in IndexedDB (512-dim CLIP + local visual signature)
 * Priority 2: Open-Vocabulary CLIP Zero-Shot (`"a minimalist black and white line drawing of a {label}"`)
 *             across 45+ doodle concepts + every user-taught word
 * Priority 3: Instant Local Trainable Float32Array Classifier fallback (584 -> 48 -> 48 concepts)
 *
 * Also provides the 25+ built-in hand-drawn procedural stroke library shared with MiSketchNet!
 */

import {
  adaptEmbeddingDimension,
  computeFallbackImageEmbedding,
  EYES_EMBED_DIM,
} from './onnxSenses';

export const VISION_FUSED_DIM = EYES_EMBED_DIM + 64 + 8; // 840 (768 CLIP + 64 grid + 8 geom)
export const VISION_HIDDEN_DIM = 48;
export const VISION_MAX_CONCEPTS = 48;

export const BUILTIN_DOODLE_CONCEPTS = [
  'heart',
  'star',
  'flower',
  'sun',
  'moon',
  'cloud',
  'rain',
  'house',
  'tree',
  'cat',
  'dog',
  'butterfly',
  'smiley',
  'rainbow',
  'boat',
  'fish',
  'bird',
  'spiral',
  'cup',
  'apple',
  'crown',
  'music',
  'umbrella',
  'balloon',
  'ghost',
] as const;

export type BuiltinDoodleConcept = (typeof BUILTIN_DOODLE_CONCEPTS)[number];

/** 45+ open-vocabulary CLIP doodle prompt concepts (augmented dynamically with user-taught labels) */
export const CLIP_OPEN_VOCAB_CONCEPTS: readonly string[] = [
  ...BUILTIN_DOODLE_CONCEPTS,
  'car',
  'rocket',
  'sword',
  'key',
  'book',
  'cake',
  'pizza',
  'ice cream',
  'glasses',
  'hat',
  'shoe',
  'mountain',
  'fire',
  'lightning',
  'leaf',
  'mushroom',
  'frog',
  'duck',
  'owl',
  'spider',
  'diamond',
  'clock',
  'bicycle',
];

export interface ExtractedVisualInput {
  hasInk: boolean;
  inkCoverage: number;
  rgba224: Uint8ClampedArray | null;
  grid20x20: Float32Array;
  geom8: Float32Array;
  normalizedStrokes: [number, number][][];
  thumbnailDataUrl: string | null;
}

export interface VisionPrediction {
  label: string;
  confidence: number; // 0..1
  runnerUpLabel: string;
  runnerUpConfidence: number;
  isUserTaught: boolean;
  source: 'taught' | 'clip' | 'local';
  fusedFeature: Float32Array;
  clipEmbedding512?: Float32Array;
}

export interface TaughtDoodlePrototype {
  id: string;
  label: string;
  fusedFeature: number[]; // VISION_FUSED_DIM floats
  /** Unified 768-dim visual embedding (zero-padded from 512-dim for B/32 & B/16) */
  clipEmbedding?: number[];
  /** Legacy 512/768 alias */
  clipEmbedding512?: number[];
  /** Encoder ID used when taught (e.g. 'clip_b32', 'clip_b16', 'clip_l14', 'fallback') */
  encoderId?: string;
  strokes: [number, number][][];
  thumbnailDataUrl: string | null;
  sampleCount: number;
  createdAt: number;
  updatedAt?: number;
}

export interface SerializedVisionBrain {
  version: 2;
  w1: number[];
  b1: number[];
  w2: number[];
  b2: number[];
  conceptLabels: string[];
  frozenLayers: string[];
  learningUpdates: number;
  taughtPrototypes: TaughtDoodlePrototype[];
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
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

function dotArrays(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = Math.min(a.length, b.length);
  let s = 0;
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

/**
 * Compares the encoder-invariant 72-dim spatial ink grid + geometric tail of two fused vectors.
 * Keeps previously taught drawings working smoothly even if the user switches CLIP Eyes tiers!
 */
function cosineTail72(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length < 72 || b.length < 72) return 0;
  const aOff = a.length - 72;
  const bOff = b.length - 72;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < 72; i++) {
    const va = a[aOff + i];
    const vb = b[bOff + i];
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const denom = Math.sqrt(na * nb);
  return denom > 1e-8 ? dot / denom : 0;
}

function createMulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Generates clean canonical normalized strokes ([0..1]x[0..1]) for all 25+ built-in doodles.
 * Shared by Neural Eyes bootstrap AND MiSketchNet's procedural sketchbook library!
 */
export function buildSyntheticDoodleStrokes(
  concept: BuiltinDoodleConcept,
  variant = 0,
): [number, number][][] {
  const jitter = (idx: number) =>
    Math.sin(idx * 13.7 + variant * 5.3) * 0.014 * (variant === 0 ? 0 : 1);
  const scale = 1 - (variant % 3) * 0.05;
  const shiftX = ((variant % 3) - 1) * 0.025;
  const shiftY = (((variant + 1) % 3) - 1) * 0.02;
  const pt = (x: number, y: number, idx: number): [number, number] => [
    clamp(0.5 + (x - 0.5) * scale + shiftX + jitter(idx), 0.05, 0.95),
    clamp(0.5 + (y - 0.5) * scale + shiftY + jitter(idx + 31), 0.05, 0.95),
  ];

  const circlePts = (
    cx: number,
    cy: number,
    rx: number,
    ry: number,
    steps = 18,
    seedOff = 0,
  ): [number, number][] => {
    const arr: [number, number][] = [];
    for (let i = 0; i <= steps; i++) {
      const a = (i / steps) * Math.PI * 2;
      arr.push(pt(cx + Math.cos(a) * rx, cy + Math.sin(a) * ry, seedOff + i));
    }
    return arr;
  };

  switch (concept) {
    case 'heart': {
      const s: [number, number][] = [];
      for (let i = 0; i <= 28; i++) {
        const t = (i / 28) * Math.PI * 2;
        const hx = 16 * Math.pow(Math.sin(t), 3);
        const hy = -(13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t));
        s.push(pt(0.5 + hx * 0.021, 0.47 + hy * 0.021, i));
      }
      return [s];
    }
    case 'star': {
      const s: [number, number][] = [];
      for (let i = 0; i <= 10; i++) {
        const ang = -Math.PI / 2 + (i * Math.PI) / 5;
        const r = i % 2 === 0 ? 0.36 : 0.15;
        s.push(pt(0.5 + Math.cos(ang) * r, 0.52 + Math.sin(ang) * r, i));
      }
      return [s];
    }
    case 'sun': {
      const strokes: [number, number][][] = [circlePts(0.5, 0.5, 0.18, 0.18, 20, 0)];
      for (let r = 0; r < 8; r++) {
        const a = (r / 8) * Math.PI * 2;
        strokes.push([
          pt(0.5 + Math.cos(a) * 0.24, 0.5 + Math.sin(a) * 0.24, r * 2),
          pt(0.5 + Math.cos(a) * 0.38, 0.5 + Math.sin(a) * 0.38, r * 2 + 1),
        ]);
      }
      return strokes;
    }
    case 'moon': {
      const outer: [number, number][] = [];
      for (let i = 0; i <= 16; i++) {
        const a = -Math.PI * 0.42 + (i / 16) * Math.PI * 1.35;
        outer.push(pt(0.52 + Math.cos(a) * 0.28, 0.5 + Math.sin(a) * 0.28, i));
      }
      for (let i = 14; i >= 0; i--) {
        const a = -Math.PI * 0.34 + (i / 14) * Math.PI * 1.18;
        outer.push(pt(0.61 + Math.cos(a) * 0.22, 0.48 + Math.sin(a) * 0.22, 20 + i));
      }
      return [outer];
    }
    case 'cloud': {
      const s: [number, number][] = [
        pt(0.24, 0.65, 1),
        pt(0.18, 0.56, 2),
        pt(0.22, 0.44, 3),
        pt(0.32, 0.40, 4),
        pt(0.38, 0.30, 5),
        pt(0.52, 0.28, 6),
        pt(0.62, 0.36, 7),
        pt(0.74, 0.38, 8),
        pt(0.82, 0.49, 9),
        pt(0.78, 0.63, 10),
        pt(0.66, 0.67, 11),
        pt(0.45, 0.67, 12),
        pt(0.24, 0.65, 13),
      ];
      return [s];
    }
    case 'rain': {
      const cloud: [number, number][] = [
        pt(0.24, 0.46, 1),
        pt(0.2, 0.36, 2),
        pt(0.32, 0.26, 3),
        pt(0.5, 0.22, 4),
        pt(0.68, 0.28, 5),
        pt(0.8, 0.38, 6),
        pt(0.74, 0.47, 7),
        pt(0.24, 0.46, 8),
      ];
      return [
        cloud,
        [pt(0.32, 0.55, 10), pt(0.27, 0.72, 11)],
        [pt(0.48, 0.56, 12), pt(0.43, 0.76, 13)],
        [pt(0.64, 0.55, 14), pt(0.59, 0.72, 15)],
        [pt(0.38, 0.72, 16), pt(0.34, 0.85, 17)],
        [pt(0.56, 0.74, 18), pt(0.52, 0.86, 19)],
      ];
    }
    case 'flower': {
      const strokes: [number, number][][] = [];
      for (let p = 0; p < 5; p++) {
        const baseA = -Math.PI / 2 + (p / 5) * Math.PI * 2;
        const cx = 0.5 + Math.cos(baseA) * 0.17;
        const cy = 0.42 + Math.sin(baseA) * 0.17;
        strokes.push(circlePts(cx, cy, 0.095, 0.095, 10, p * 12));
      }
      strokes.push([pt(0.5, 0.54, 70), pt(0.5, 0.85, 71)]);
      return strokes;
    }
    case 'tree': {
      const trunk: [number, number][] = [
        pt(0.46, 0.85, 1),
        pt(0.46, 0.55, 2),
        pt(0.54, 0.55, 3),
        pt(0.54, 0.85, 4),
      ];
      const crown: [number, number][] = [];
      for (let i = 0; i <= 20; i++) {
        const a = (i / 20) * Math.PI * 2;
        const rad = 0.24 + 0.04 * Math.sin(a * 5);
        crown.push(pt(0.5 + Math.cos(a) * rad, 0.37 + Math.sin(a) * rad * 0.88, 10 + i));
      }
      return [trunk, crown];
    }
    case 'house': {
      return [
        [pt(0.2, 0.48, 1), pt(0.5, 0.2, 2), pt(0.8, 0.48, 3), pt(0.2, 0.48, 4)],
        [pt(0.26, 0.48, 5), pt(0.26, 0.82, 6), pt(0.74, 0.82, 7), pt(0.74, 0.48, 8)],
        [pt(0.44, 0.82, 9), pt(0.44, 0.62, 10), pt(0.56, 0.62, 11), pt(0.56, 0.82, 12)],
      ];
    }
    case 'cat': {
      const head: [number, number][] = [
        pt(0.28, 0.46, 1),
        pt(0.26, 0.24, 2),
        pt(0.41, 0.36, 3),
        pt(0.59, 0.36, 4),
        pt(0.74, 0.24, 5),
        pt(0.72, 0.46, 6),
        pt(0.76, 0.62, 7),
        pt(0.64, 0.76, 8),
        pt(0.36, 0.76, 9),
        pt(0.24, 0.62, 10),
        pt(0.28, 0.46, 11),
      ];
      return [
        head,
        [pt(0.18, 0.58, 12), pt(0.34, 0.6, 13)],
        [pt(0.66, 0.6, 14), pt(0.82, 0.58, 15)],
        [pt(0.42, 0.52, 16), pt(0.42, 0.55, 17)],
        [pt(0.58, 0.52, 18), pt(0.58, 0.55, 19)],
      ];
    }
    case 'dog': {
      const face = circlePts(0.5, 0.54, 0.21, 0.2, 18, 0);
      const earL: [number, number][] = [
        pt(0.32, 0.4, 20),
        pt(0.2, 0.52, 21),
        pt(0.22, 0.68, 22),
        pt(0.31, 0.62, 23),
      ];
      const earR: [number, number][] = [
        pt(0.68, 0.4, 24),
        pt(0.8, 0.52, 25),
        pt(0.78, 0.68, 26),
        pt(0.69, 0.62, 27),
      ];
      const snout = circlePts(0.5, 0.59, 0.055, 0.04, 10, 30);
      return [face, earL, earR, snout];
    }
    case 'butterfly': {
      const body: [number, number][] = [pt(0.5, 0.28, 1), pt(0.5, 0.74, 2)];
      const wingL: [number, number][] = [
        pt(0.5, 0.44, 3),
        pt(0.24, 0.24, 4),
        pt(0.18, 0.44, 5),
        pt(0.34, 0.54, 6),
        pt(0.24, 0.7, 7),
        pt(0.42, 0.72, 8),
        pt(0.5, 0.58, 9),
      ];
      const wingR: [number, number][] = [
        pt(0.5, 0.44, 10),
        pt(0.76, 0.24, 11),
        pt(0.82, 0.44, 12),
        pt(0.66, 0.54, 13),
        pt(0.76, 0.7, 14),
        pt(0.58, 0.72, 15),
        pt(0.5, 0.58, 16),
      ];
      return [
        body,
        wingL,
        wingR,
        [pt(0.5, 0.28, 17), pt(0.42, 0.18, 18)],
        [pt(0.5, 0.28, 19), pt(0.58, 0.18, 20)],
      ];
    }
    case 'smiley': {
      const head = circlePts(0.5, 0.5, 0.3, 0.3, 24, 0);
      const smile: [number, number][] = [];
      for (let i = 0; i <= 10; i++) {
        const a = Math.PI * 0.18 + (i / 10) * Math.PI * 0.64;
        smile.push(pt(0.5 + Math.cos(a) * 0.16, 0.52 + Math.sin(a) * 0.14, 30 + i));
      }
      return [
        head,
        circlePts(0.39, 0.42, 0.025, 0.035, 8, 50),
        circlePts(0.61, 0.42, 0.025, 0.035, 8, 60),
        smile,
      ];
    }
    case 'rainbow': {
      const arcs: [number, number][][] = [];
      [0.34, 0.27, 0.2].forEach((r, idx) => {
        const arc: [number, number][] = [];
        for (let i = 0; i <= 16; i++) {
          const a = Math.PI + (i / 16) * Math.PI;
          arc.push(pt(0.5 + Math.cos(a) * r, 0.68 + Math.sin(a) * r, idx * 20 + i));
        }
        arcs.push(arc);
      });
      return arcs;
    }
    case 'boat': {
      return [
        [pt(0.18, 0.62, 1), pt(0.82, 0.62, 2), pt(0.7, 0.78, 3), pt(0.3, 0.78, 4), pt(0.18, 0.62, 5)],
        [pt(0.5, 0.62, 6), pt(0.5, 0.22, 7), pt(0.74, 0.56, 8), pt(0.5, 0.56, 9)],
      ];
    }
    case 'fish': {
      const body: [number, number][] = [
        pt(0.22, 0.5, 1),
        pt(0.38, 0.34, 2),
        pt(0.6, 0.38, 3),
        pt(0.72, 0.5, 4),
        pt(0.84, 0.36, 5),
        pt(0.84, 0.64, 6),
        pt(0.72, 0.5, 7),
        pt(0.6, 0.62, 8),
        pt(0.38, 0.66, 9),
        pt(0.22, 0.5, 10),
      ];
      return [body, circlePts(0.36, 0.46, 0.024, 0.024, 8, 20)];
    }
    case 'bird': {
      const body: [number, number][] = [
        pt(0.24, 0.56, 1),
        pt(0.38, 0.36, 2),
        pt(0.58, 0.36, 3),
        pt(0.72, 0.48, 4),
        pt(0.62, 0.66, 5),
        pt(0.34, 0.66, 6),
        pt(0.24, 0.56, 7),
      ];
      const wing: [number, number][] = [
        pt(0.42, 0.52, 10),
        pt(0.52, 0.44, 11),
        pt(0.6, 0.54, 12),
      ];
      const beak: [number, number][] = [pt(0.71, 0.46, 14), pt(0.82, 0.5, 15), pt(0.71, 0.53, 16)];
      return [body, wing, beak];
    }
    case 'spiral': {
      const s: [number, number][] = [];
      for (let i = 0; i <= 36; i++) {
        const t = (i / 36) * Math.PI * 5.2;
        const r = 0.03 + (i / 36) * 0.34;
        s.push(pt(0.5 + Math.cos(t) * r, 0.5 + Math.sin(t) * r, i));
      }
      return [s];
    }
    case 'cup': {
      const mug: [number, number][] = [
        pt(0.28, 0.42, 1),
        pt(0.68, 0.42, 2),
        pt(0.65, 0.76, 3),
        pt(0.31, 0.76, 4),
        pt(0.28, 0.42, 5),
      ];
      const handle: [number, number][] = [
        pt(0.68, 0.48, 6),
        pt(0.8, 0.5, 7),
        pt(0.8, 0.64, 8),
        pt(0.66, 0.67, 9),
      ];
      const steam1: [number, number][] = [pt(0.42, 0.36, 10), pt(0.4, 0.28, 11), pt(0.44, 0.21, 12)];
      const steam2: [number, number][] = [pt(0.54, 0.36, 13), pt(0.56, 0.28, 14), pt(0.52, 0.21, 15)];
      return [mug, handle, steam1, steam2];
    }
    case 'apple': {
      const body: [number, number][] = [
        pt(0.5, 0.36, 1),
        pt(0.36, 0.32, 2),
        pt(0.24, 0.46, 3),
        pt(0.28, 0.7, 4),
        pt(0.42, 0.8, 5),
        pt(0.5, 0.76, 6),
        pt(0.58, 0.8, 7),
        pt(0.72, 0.7, 8),
        pt(0.76, 0.46, 9),
        pt(0.64, 0.32, 10),
        pt(0.5, 0.36, 11),
      ];
      const stem: [number, number][] = [pt(0.5, 0.36, 12), pt(0.52, 0.22, 13)];
      const leaf: [number, number][] = [
        pt(0.52, 0.26, 14),
        pt(0.64, 0.22, 15),
        pt(0.6, 0.32, 16),
        pt(0.52, 0.26, 17),
      ];
      return [body, stem, leaf];
    }
    case 'crown': {
      return [
        [
          pt(0.2, 0.72, 1),
          pt(0.22, 0.34, 2),
          pt(0.38, 0.54, 3),
          pt(0.5, 0.28, 4),
          pt(0.62, 0.54, 5),
          pt(0.78, 0.34, 6),
          pt(0.8, 0.72, 7),
          pt(0.2, 0.72, 8),
        ],
      ];
    }
    case 'music': {
      const head1 = circlePts(0.34, 0.72, 0.08, 0.06, 12, 0);
      const head2 = circlePts(0.64, 0.66, 0.08, 0.06, 12, 16);
      const stems: [number, number][] = [
        pt(0.41, 0.72, 30),
        pt(0.41, 0.28, 31),
        pt(0.71, 0.22, 32),
        pt(0.71, 0.66, 33),
      ];
      return [head1, head2, stems];
    }
    case 'umbrella': {
      const dome: [number, number][] = [];
      for (let i = 0; i <= 14; i++) {
        const a = Math.PI + (i / 14) * Math.PI;
        dome.push(pt(0.5 + Math.cos(a) * 0.32, 0.52 + Math.sin(a) * 0.26, i));
      }
      dome.push(pt(0.18, 0.52, 16));
      const handle: [number, number][] = [
        pt(0.5, 0.52, 20),
        pt(0.5, 0.78, 21),
        pt(0.44, 0.84, 22),
        pt(0.38, 0.79, 23),
      ];
      return [dome, handle];
    }
    case 'balloon': {
      const orb = circlePts(0.5, 0.38, 0.2, 0.24, 20, 0);
      const stringPts: [number, number][] = [
        pt(0.5, 0.62, 24),
        pt(0.47, 0.72, 25),
        pt(0.53, 0.8, 26),
        pt(0.49, 0.88, 27),
      ];
      return [orb, stringPts];
    }
    case 'ghost': {
      const body: [number, number][] = [
        pt(0.28, 0.76, 1),
        pt(0.28, 0.42, 2),
        pt(0.36, 0.24, 3),
        pt(0.5, 0.2, 4),
        pt(0.64, 0.24, 5),
        pt(0.72, 0.42, 6),
        pt(0.72, 0.76, 7),
        pt(0.62, 0.68, 8),
        pt(0.5, 0.78, 9),
        pt(0.38, 0.68, 10),
        pt(0.28, 0.76, 11),
      ];
      return [
        body,
        circlePts(0.42, 0.44, 0.03, 0.04, 8, 20),
        circlePts(0.58, 0.44, 0.03, 0.04, 8, 30),
      ];
    }
  }
}

/**
 * Pure-TS stroke normalizer & rasterizer into a 20x20 ink grid + 8 geometric descriptors.
 * Works identically in browser and Node.js unit tests with zero DOM dependency!
 */
export function extractStrokeFeatures(rawStrokes: [number, number][][]): {
  hasInk: boolean;
  inkCoverage: number;
  grid20x20: Float32Array;
  geom8: Float32Array;
  normalizedStrokes: [number, number][][];
} {
  const valid = rawStrokes.filter((s) => s.length >= 2);
  const grid = new Float32Array(400);
  const geom = new Float32Array(8);
  if (valid.length === 0) {
    return { hasInk: false, inkCoverage: 0, grid20x20: grid, geom8: geom, normalizedStrokes: [] };
  }

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const s of valid) {
    for (const [x, y] of s) {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }

  const w = Math.max(0.02, maxX - minX);
  const h = Math.max(0.02, maxY - minY);
  const side = Math.max(w, h);
  const pad = side * 0.14;
  const boxSide = side + pad * 2;
  const ox = (minX + maxX) * 0.5 - boxSide * 0.5;
  const oy = (minY + maxY) * 0.5 - boxSide * 0.5;

  const normalizedStrokes: [number, number][][] = valid.map((s) =>
    s.map(([x, y]) => [
      clamp((x - ox) / boxSide, 0.02, 0.98),
      clamp((y - oy) / boxSide, 0.02, 0.98),
    ]),
  );

  let totalLength = 0;
  let closedSum = 0;
  let sharpTurns = 0;
  let totalTurns = 0;
  let weightedY = 0;
  let pointCount = 0;

  const splat = (nx: number, ny: number) => {
    const gx = nx * 19;
    const gy = ny * 19;
    const cx = Math.round(gx);
    const cy = Math.round(gy);
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const px = cx + dx;
        const py = cy + dy;
        if (px < 0 || px >= 20 || py < 0 || py >= 20) continue;
        const d = Math.hypot(px - gx, py - gy);
        if (d < 1.35) {
          const val = clamp(1 - d / 1.35, 0, 1);
          const idx = py * 20 + px;
          if (val > grid[idx]) grid[idx] = val;
        }
      }
    }
  };

  for (const s of normalizedStrokes) {
    const first = s[0];
    const last = s[s.length - 1];
    const endDist = Math.hypot(last[0] - first[0], last[1] - first[1]);
    closedSum += clamp(1 - endDist / 0.32, 0, 1);

    for (let i = 0; i < s.length; i++) {
      weightedY += s[i][1];
      pointCount++;
      if (i > 0) {
        const dx = s[i][0] - s[i - 1][0];
        const dy = s[i][1] - s[i - 1][1];
        const segLen = Math.hypot(dx, dy);
        totalLength += segLen;
        const steps = Math.max(1, Math.ceil(segLen * 36));
        for (let k = 0; k <= steps; k++) {
          const t = k / steps;
          splat(s[i - 1][0] + dx * t, s[i - 1][1] + dy * t);
        }
      }
      if (i > 1) {
        const ax = s[i - 1][0] - s[i - 2][0];
        const ay = s[i - 1][1] - s[i - 2][1];
        const bx = s[i][0] - s[i - 1][0];
        const by = s[i][1] - s[i - 1][1];
        const al = Math.hypot(ax, ay);
        const bl = Math.hypot(bx, by);
        if (al > 0.008 && bl > 0.008) {
          const cosA = clamp((ax * bx + ay * by) / (al * bl), -1, 1);
          if (cosA < 0.45) sharpTurns++;
          totalTurns++;
        }
      }
    }
  }

  let inkSum = 0;
  let hSym = 0;
  let vSym = 0;
  for (let y = 0; y < 20; y++) {
    for (let x = 0; x < 20; x++) {
      const v = grid[y * 20 + x];
      inkSum += v;
      hSym += 1 - Math.abs(v - grid[y * 20 + (19 - x)]);
      vSym += 1 - Math.abs(v - grid[(19 - y) * 20 + x]);
    }
  }

  const inkCoverage = inkSum / 400;
  geom[0] = clamp(normalizedStrokes.length / 8, 0, 1);
  geom[1] = closedSum / normalizedStrokes.length;
  geom[2] = clamp(Math.log2(w / h) * 0.35 + 0.5, 0, 1);
  geom[3] = hSym / 400;
  geom[4] = vSym / 400;
  geom[5] = clamp(inkCoverage * 3.2, 0, 1);
  geom[6] = totalTurns > 0 ? clamp(sharpTurns / totalTurns, 0, 1) : 0;
  geom[7] =
    clamp(totalLength / 6, 0, 1) * 0.5 +
    (pointCount > 0 ? (weightedY / pointCount) * 0.5 : 0.25);

  return {
    hasInk: inkCoverage > 0.006,
    inkCoverage,
    grid20x20: grid,
    geom8: geom,
    normalizedStrokes,
  };
}

/**
 * Extracts cropped & padded 224x224 RGBA image (for ONNX CLIP ViT-B/32) + 20x20 ink grid
 * + geometric stroke descriptors directly from an HTMLCanvasElement.
 */
export function extractCanvasVisualFeatures(
  canvas: HTMLCanvasElement,
  recentStrokes: [number, number][][] = [],
): ExtractedVisualInput {
  const strokeFeat = extractStrokeFeatures(recentStrokes);
  const w = canvas.width;
  const h = canvas.height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx || w <= 0 || h <= 0) {
    return {
      ...strokeFeat,
      rgba224: null,
      thumbnailDataUrl: null,
    };
  }

  const src = ctx.getImageData(0, 0, w, h).data;
  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;
  let inkPixels = 0;

  const step = Math.max(1, Math.floor(w / 256));
  for (let y = 0; y < h; y += step) {
    for (let x = 0; x < w; x += step) {
      const idx = (y * w + x) * 4;
      const alpha = src[idx + 3] / 255;
      if (alpha < 0.15) continue;
      const rawLum = (src[idx] * 0.299 + src[idx + 1] * 0.587 + src[idx + 2] * 0.114) / 255;
      const effLum = rawLum * alpha + (1 - alpha);
      if (effLum < 0.72) {
        inkPixels++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (inkPixels < 6 && !strokeFeat.hasInk) {
    return {
      hasInk: false,
      inkCoverage: 0,
      rgba224: null,
      grid20x20: strokeFeat.grid20x20,
      geom8: strokeFeat.geom8,
      normalizedStrokes: strokeFeat.normalizedStrokes,
      thumbnailDataUrl: null,
    };
  }

  const bw = Math.max(24, maxX - minX);
  const bh = Math.max(24, maxY - minY);
  const side = Math.min(Math.max(w, h), Math.max(bw, bh) * 1.28);
  const cx = maxX >= 0 ? (minX + maxX) * 0.5 : w * 0.5;
  const cy = maxY >= 0 ? (minY + maxY) * 0.5 : h * 0.5;
  const sx = clamp(cx - side * 0.5, 0, Math.max(0, w - side));
  const sy = clamp(cy - side * 0.5, 0, Math.max(0, h - side));

  const cropCanvas = document.createElement('canvas');
  cropCanvas.width = 224;
  cropCanvas.height = 224;
  const cctx = cropCanvas.getContext('2d', { willReadFrequently: true });
  let rgba224: Uint8ClampedArray | null = null;
  let thumbnailDataUrl: string | null = null;

  if (cctx) {
    cctx.fillStyle = '#faf9f5';
    cctx.fillRect(0, 0, 224, 224);
    cctx.drawImage(canvas, sx, sy, side, side, 0, 0, 224, 224);
    rgba224 = cctx.getImageData(0, 0, 224, 224).data;

    const thumb = document.createElement('canvas');
    thumb.width = 72;
    thumb.height = 72;
    const tctx = thumb.getContext('2d');
    if (tctx) {
      tctx.fillStyle = '#faf9f5';
      tctx.fillRect(0, 0, 72, 72);
      tctx.drawImage(cropCanvas, 0, 0, 72, 72);
      thumbnailDataUrl = thumb.toDataURL('image/png');
    }
  }

  let grid20x20 = strokeFeat.grid20x20;
  let geom8 = strokeFeat.geom8;
  if (!strokeFeat.hasInk && rgba224) {
    grid20x20 = new Float32Array(400);
    for (let gy = 0; gy < 20; gy++) {
      const py0 = Math.floor((gy * 224) / 20);
      const py1 = Math.floor(((gy + 1) * 224) / 20);
      for (let gx = 0; gx < 20; gx++) {
        const px0 = Math.floor((gx * 224) / 20);
        const px1 = Math.floor(((gx + 1) * 224) / 20);
        let dark = 0;
        let cnt = 0;
        for (let py = py0; py < py1; py += 2) {
          for (let px = px0; px < px1; px += 2) {
            const idx = (py * 224 + px) * 4;
            const lum =
              (rgba224[idx] * 0.299 + rgba224[idx + 1] * 0.587 + rgba224[idx + 2] * 0.114) / 255;
            dark += clamp((0.88 - lum) / 0.65, 0, 1);
            cnt++;
          }
        }
        grid20x20[gy * 20 + gx] = cnt > 0 ? dark / cnt : 0;
      }
    }
    geom8 = new Float32Array([
      0.25,
      0.5,
      clamp(Math.log2(bw / bh) * 0.35 + 0.5, 0, 1),
      0.7,
      0.65,
      clamp(inkPixels / 2500, 0, 1),
      0.35,
      0.5,
    ]);
  }

  return {
    hasInk: true,
    inkCoverage: Math.max(
      strokeFeat.inkCoverage,
      inkPixels / Math.max(1, (w / step) * (h / step)),
    ),
    rgba224,
    grid20x20,
    geom8,
    normalizedStrokes: strokeFeat.normalizedStrokes,
    thumbnailDataUrl,
  };
}

/**
 * Fuses 512-dim CLIP/fallback visual embedding + 64-dim 8x8 pooled ink grid + 8 geometric descriptors
 * into a single L2-normalized 584-dim feature vector.
 */
export function buildFusedVisualFeature(
  visualEmbed512: Float32Array,
  grid20x20: Float32Array,
  geom8: Float32Array,
): Float32Array {
  const fused = new Float32Array(VISION_FUSED_DIM);
  const nVis = Math.min(EYES_EMBED_DIM, visualEmbed512.length);
  for (let i = 0; i < nVis; i++) {
    fused[i] = (visualEmbed512[i] ?? 0) * 1.1;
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
      fused[EYES_EMBED_DIM + by * 8 + bx] = (count > 0 ? sum / count : 0) * 0.9;
    }
  }
  for (let i = 0; i < 8; i++) {
    fused[EYES_EMBED_DIM + 64 + i] = (geom8[i] ?? 0) * 0.85;
  }
  return l2Normalize(fused);
}

export class MiVisionBrain {
  // Trainable classifier head: 584 -> 48 -> 48 (~30,432 trainable params)
  public w1 = new Float32Array(VISION_HIDDEN_DIM * VISION_FUSED_DIM);
  public b1 = new Float32Array(VISION_HIDDEN_DIM);
  public w2 = new Float32Array(VISION_MAX_CONCEPTS * VISION_HIDDEN_DIM);
  public b2 = new Float32Array(VISION_MAX_CONCEPTS);

  public conceptLabels: string[] = [...BUILTIN_DOODLE_CONCEPTS];
  public frozenLayers = new Set<string>();
  public learningUpdates = 0;
  public taughtPrototypes: TaughtDoodlePrototype[] = [];

  private builtinPrototypes = new Map<string, Float32Array[]>();
  private hiddenBuf = new Float32Array(VISION_HIDDEN_DIM);
  private probsBuf = new Float32Array(VISION_MAX_CONCEPTS);
  private undoStack: Array<{ w1: Float32Array; b1: Float32Array; w2: Float32Array; b2: Float32Array }> = [];

  constructor(seed = 55319) {
    this.buildBuiltinPrototypes();
    this.initWeights(seed);
    this.bootstrapClassifier(6);
  }

  public getParamCount(): number {
    return this.w1.length + this.b1.length + this.w2.length + this.b2.length;
  }

  public getClipCandidateLabels(): string[] {
    const set = new Set<string>(CLIP_OPEN_VOCAB_CONCEPTS);
    for (const p of this.taughtPrototypes) {
      if (p.label) set.add(p.label);
    }
    return Array.from(set);
  }

  private buildBuiltinPrototypes(): void {
    this.builtinPrototypes.clear();
    for (const concept of BUILTIN_DOODLE_CONCEPTS) {
      const variants: Float32Array[] = [];
      for (let v = 0; v < 3; v++) {
        const strokes = buildSyntheticDoodleStrokes(concept, v);
        const feat = extractStrokeFeatures(strokes);
        const imgVec = computeFallbackImageEmbedding(feat.grid20x20, feat.geom8);
        variants.push(buildFusedVisualFeature(imgVec, feat.grid20x20, feat.geom8));
      }
      this.builtinPrototypes.set(concept, variants);
    }
  }

  public initWeights(seed = 55319): void {
    const rng = createMulberry32(seed);
    const s1 = Math.sqrt(2 / (VISION_FUSED_DIM + VISION_HIDDEN_DIM));
    for (let i = 0; i < this.w1.length; i++) this.w1[i] = (rng() * 2 - 1) * s1;
    this.b1.fill(0);
    const s2 = Math.sqrt(2 / (VISION_HIDDEN_DIM + VISION_MAX_CONCEPTS));
    for (let i = 0; i < this.w2.length; i++) this.w2[i] = (rng() * 2 - 1) * s2;
    this.b2.fill(0);
    this.learningUpdates = 0;
  }

  public bootstrapClassifier(epochs = 6, lr = 0.1): void {
    const activeCount = this.conceptLabels.length;
    for (let ep = 0; ep < epochs; ep++) {
      for (let c = 0; c < BUILTIN_DOODLE_CONCEPTS.length; c++) {
        const vecs = this.builtinPrototypes.get(BUILTIN_DOODLE_CONCEPTS[c]) ?? [];
        for (const vec of vecs) {
          this.trainStepInternal(vec, c, activeCount, lr, false);
        }
      }
      for (const proto of this.taughtPrototypes) {
        const c = this.conceptLabels.indexOf(proto.label);
        if (c >= 0 && proto.fusedFeature.length === VISION_FUSED_DIM) {
          this.trainStepInternal(Float32Array.from(proto.fusedFeature), c, activeCount, lr * 1.4, false);
        }
      }
    }
  }

  private forwardMlp(fused: Float32Array, activeCount: number): Float32Array {
    for (let h = 0; h < VISION_HIDDEN_DIM; h++) {
      let sum = this.b1[h];
      const off = h * VISION_FUSED_DIM;
      for (let i = 0; i < VISION_FUSED_DIM; i++) {
        sum += this.w1[off + i] * fused[i];
      }
      this.hiddenBuf[h] = Math.tanh(sum);
    }

    let maxLogit = -Infinity;
    const logits = new Float32Array(activeCount);
    for (let c = 0; c < activeCount; c++) {
      let sum = this.b2[c];
      const off = c * VISION_HIDDEN_DIM;
      for (let h = 0; h < VISION_HIDDEN_DIM; h++) {
        sum += this.w2[off + h] * this.hiddenBuf[h];
      }
      logits[c] = sum;
      if (sum > maxLogit) maxLogit = sum;
    }

    let expSum = 0;
    for (let c = 0; c < activeCount; c++) {
      const e = Math.exp(clamp(logits[c] - maxLogit, -20, 20));
      this.probsBuf[c] = e;
      expSum += e;
    }
    const inv = expSum > 1e-12 ? 1 / expSum : 1 / Math.max(1, activeCount);
    for (let c = 0; c < activeCount; c++) this.probsBuf[c] *= inv;
    return this.probsBuf;
  }

  private trainStepInternal(
    fused: Float32Array,
    targetIdx: number,
    activeCount: number,
    lr: number,
    countUpdate: boolean,
  ): void {
    const probs = this.forwardMlp(fused, activeCount);
    const dHidden = new Float32Array(VISION_HIDDEN_DIM);
    const freezeW2 = this.frozenLayers.has('vision_w2');

    for (let c = 0; c < activeCount; c++) {
      const g = probs[c] - (c === targetIdx ? 1 : 0);
      const off = c * VISION_HIDDEN_DIM;
      for (let h = 0; h < VISION_HIDDEN_DIM; h++) {
        dHidden[h] += this.w2[off + h] * g;
        if (!freezeW2) {
          this.w2[off + h] = clamp(this.w2[off + h] - lr * g * this.hiddenBuf[h], -5, 5);
        }
      }
      if (!freezeW2) {
        this.b2[c] = clamp(this.b2[c] - lr * g * 0.5, -5, 5);
      }
    }

    if (!this.frozenLayers.has('vision_w1')) {
      for (let h = 0; h < VISION_HIDDEN_DIM; h++) {
        const dt = dHidden[h] * (1 - this.hiddenBuf[h] * this.hiddenBuf[h]);
        if (Math.abs(dt) < 1e-7) continue;
        const off = h * VISION_FUSED_DIM;
        for (let i = 0; i < VISION_FUSED_DIM; i++) {
          this.w1[off + i] = clamp(this.w1[off + i] - lr * dt * fused[i], -5, 5);
        }
        this.b1[h] = clamp(this.b1[h] - lr * dt * 0.5, -5, 5);
      }
    }

    if (countUpdate) this.learningUpdates += 1;
  }

  /**
   * 3-Tier Hybrid Doodle Prediction:
   *  - Priority 1: User-Taught Prototypes in IndexedDB (CLIP 512-dim + local 584-dim cosine similarity)
   *  - Priority 2: Open-Vocabulary CLIP zero-shot sketch scores (if CLIP is loaded)
   *  - Priority 3: Local trainable classifier + built-in prototype matching
   */
  public predictHybrid(
    fused: Float32Array,
    clipEmbedding?: Float32Array,
    clipZeroShotScores?: Array<{ label: string; score: number }>,
    activeEncoderId?: string,
  ): VisionPrediction {
    const queryClip = clipEmbedding
      ? adaptEmbeddingDimension(clipEmbedding, EYES_EMBED_DIM)
      : undefined;

    // Priority 1: Check User-Taught Visual Prototypes first (encoder-aware & 512/768-dim safe!)
    let bestTaught: { label: string; sim: number } | null = null;
    let secondTaughtSim = 0;
    for (const taught of this.taughtPrototypes) {
      let sim = 0;
      const rawStoredClip = taught.clipEmbedding ?? taught.clipEmbedding512;
      const sameEncoder =
        !activeEncoderId ||
        !taught.encoderId ||
        taught.encoderId === activeEncoderId;

      if (queryClip && rawStoredClip && rawStoredClip.length > 0 && sameEncoder) {
        const storedClip = adaptEmbeddingDimension(rawStoredClip, EYES_EMBED_DIM);
        const clipSim = dotArrays(queryClip, storedClip);
        const localSim =
          taught.fusedFeature.length === VISION_FUSED_DIM
            ? dotArrays(fused, taught.fusedFeature)
            : cosineTail72(fused, taught.fusedFeature);
        sim = clipSim * 0.65 + localSim * 0.35;
      } else if (taught.fusedFeature.length === VISION_FUSED_DIM && sameEncoder) {
        sim = dotArrays(fused, taught.fusedFeature);
      } else if (taught.fusedFeature.length >= 72) {
        // Cross-encoder switch (e.g. taught on CLIP-B/32 512d, now running CLIP-L/14 768d):
        // Compare encoder-invariant 8x8 ink grid + 8 geometric descriptors cleanly!
        sim = cosineTail72(fused, taught.fusedFeature);
      }

      if (!bestTaught || sim > bestTaught.sim) {
        if (bestTaught) secondTaughtSim = Math.max(secondTaughtSim, bestTaught.sim);
        bestTaught = { label: taught.label, sim };
      } else if (sim > secondTaughtSim) {
        secondTaughtSim = sim;
      }
    }

    if (bestTaught && bestTaught.sim >= 0.78) {
      const margin = Math.max(0, bestTaught.sim - secondTaughtSim);
      return {
        label: bestTaught.label,
        confidence: clamp(bestTaught.sim * 0.88 + margin * 0.4, 0.55, 0.99),
        runnerUpLabel: clipZeroShotScores?.[0]?.label ?? 'doodle',
        runnerUpConfidence: clamp(secondTaughtSim * 0.7, 0.05, 0.8),
        isUserTaught: true,
        source: 'taught',
        fusedFeature: new Float32Array(fused),
        clipEmbedding512: queryClip,
      };
    }

    // Priority 2: Open-Vocabulary CLIP / Slot 2 Zero-Shot ONLY when both score AND top-1 vs top-2 margin are confident
    if (clipZeroShotScores && clipZeroShotScores.length > 0) {
      const top = clipZeroShotScores[0];
      const runner = clipZeroShotScores[1] ?? { label: 'doodle', score: 0.05 };
      const margin = clipZeroShotScores.length > 1 ? top.score - runner.score : top.score;
      if (top.score >= 0.32 && margin >= 0.08) {
        const conf = clamp(0.42 + top.score * 0.65 + margin * 0.35, 0.35, 0.98);
        return {
          label: top.label,
          confidence: conf,
          runnerUpLabel: runner.label,
          runnerUpConfidence: clamp(runner.score, 0.02, 0.85),
          isUserTaught: this.taughtPrototypes.some((p) => p.label === top.label),
          source: 'clip',
          fusedFeature: new Float32Array(fused),
          clipEmbedding512: queryClip,
        };
      }
    }

    // Priority 3: Local Trainable Classifier + Built-In / Taught Prototype Similarity
    const local = this.predict(fused);
    return {
      ...local,
      clipEmbedding512: queryClip,
    };
  }

  public predict(fused: Float32Array): VisionPrediction {
    const activeCount = this.conceptLabels.length;
    const mlpProbs = this.forwardMlp(fused, activeCount);

    const scores = new Float32Array(activeCount);
    const isTaughtSlot = new Uint8Array(activeCount);

    for (let c = 0; c < activeCount; c++) {
      const label = this.conceptLabels[c];
      let bestSim = -1;
      const builtins = this.builtinPrototypes.get(label);
      if (builtins) {
        for (const proto of builtins) {
          const s = dotArrays(fused, proto);
          if (s > bestSim) bestSim = s;
        }
      }
      for (const taught of this.taughtPrototypes) {
        if (taught.label !== label || taught.fusedFeature.length !== VISION_FUSED_DIM) continue;
        const s = dotArrays(fused, taught.fusedFeature);
        if (s > bestSim) {
          bestSim = s;
          isTaughtSlot[c] = 1;
        }
      }
      const simPos = Math.max(0, bestSim);
      scores[c] =
        simPos * 0.62 + mlpProbs[c] * 0.38 + (isTaughtSlot[c] && simPos > 0.72 ? 0.16 : 0);
    }

    let bestIdx = 0;
    let secondIdx = activeCount > 1 ? 1 : 0;
    for (let c = 0; c < activeCount; c++) {
      if (scores[c] > scores[bestIdx]) {
        secondIdx = bestIdx;
        bestIdx = c;
      } else if (c !== bestIdx && scores[c] > scores[secondIdx]) {
        secondIdx = c;
      }
    }

    const topScore = scores[bestIdx];
    const margin = Math.max(0, topScore - scores[secondIdx]);
    const confidence = clamp(topScore * 0.82 + margin * 0.95, 0.05, 0.99);
    const runnerUpConfidence = clamp(scores[secondIdx] * 0.8, 0.01, 0.95);

    return {
      label: this.conceptLabels[bestIdx] ?? 'doodle',
      confidence,
      runnerUpLabel: this.conceptLabels[secondIdx] ?? 'star',
      runnerUpConfidence,
      isUserTaught: isTaughtSlot[bestIdx] === 1,
      source: isTaughtSlot[bestIdx] === 1 ? 'taught' : 'local',
      fusedFeature: new Float32Array(fused),
    };
  }

  /**
   * True few-shot on-device visual teaching: adds new concept label if unseen,
   * increments sampleCount if re-teaching/confirming an existing concept,
   * runs online gradient updates on W1/W2, and stores visual prototype + CLIP embedding + raw strokes.
   */
  public teachConcept(
    rawLabel: string,
    fused: Float32Array,
    strokes: [number, number][][],
    thumbnailDataUrl: string | null = null,
    clipEmbedding?: Float32Array,
    encoderId?: string,
  ): TaughtDoodlePrototype {
    const label =
      rawLabel
        .trim()
        .toLowerCase()
        .replace(/[^a-z0-9\s-]/g, '')
        .slice(0, 28) || 'doodle';

    let conceptIdx = this.conceptLabels.indexOf(label);
    if (conceptIdx < 0) {
      if (this.conceptLabels.length < VISION_MAX_CONCEPTS) {
        this.conceptLabels.push(label);
        conceptIdx = this.conceptLabels.length - 1;
      } else {
        conceptIdx = BUILTIN_DOODLE_CONCEPTS.length;
        this.conceptLabels[conceptIdx] = label;
      }
    }

    const adaptedClip = clipEmbedding
      ? Array.from(adaptEmbeddingDimension(clipEmbedding, EYES_EMBED_DIM))
      : undefined;
    const existing = this.taughtPrototypes.find((p) => p.label === label);
    const now = Date.now();
    const proto: TaughtDoodlePrototype = existing
      ? {
          ...existing,
          fusedFeature: Array.from(fused),
          clipEmbedding: adaptedClip ?? existing.clipEmbedding,
          clipEmbedding512: adaptedClip ?? existing.clipEmbedding512,
          encoderId: encoderId ?? existing.encoderId,
          strokes: strokes.length > 0 ? strokes.slice(0, 24) : existing.strokes,
          thumbnailDataUrl: thumbnailDataUrl ?? existing.thumbnailDataUrl,
          sampleCount: (existing.sampleCount || 1) + 1,
          updatedAt: now,
        }
      : {
          id: `doodle_${now}_${Math.random().toString(36).slice(2, 6)}`,
          label,
          fusedFeature: Array.from(fused),
          clipEmbedding: adaptedClip,
          clipEmbedding512: adaptedClip,
          encoderId,
          strokes: strokes.slice(0, 24),
          thumbnailDataUrl,
          sampleCount: 1,
          createdAt: now,
          updatedAt: now,
        };

    if (existing) {
      this.taughtPrototypes = [
        proto,
        ...this.taughtPrototypes.filter((p) => p.id !== existing.id),
      ].slice(0, 48);
    } else {
      this.taughtPrototypes = [proto, ...this.taughtPrototypes].slice(0, 48);
    }

    const activeCount = this.conceptLabels.length;
    for (let step = 0; step < 12; step++) {
      this.trainStepInternal(fused, conceptIdx, activeCount, 0.14, step === 0);
    }

    return proto;
  }

  public renameTaughtPrototype(id: string, newRawLabel: string): void {
    const label = newRawLabel
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9\s-]/g, '')
      .slice(0, 28);
    if (!label) return;
    this.taughtPrototypes = this.taughtPrototypes.map((p) =>
      p.id === id ? { ...p, label, updatedAt: Date.now() } : p,
    );
    this.retrainFromPrototypes();
  }

  public deleteTaughtPrototype(id: string): void {
    this.taughtPrototypes = this.taughtPrototypes.filter((p) => p.id !== id);
    this.retrainFromPrototypes();
  }

  public retrainFromPrototypes(): void {
    const nextLabels: string[] = [...BUILTIN_DOODLE_CONCEPTS];
    for (const p of this.taughtPrototypes) {
      if (!nextLabels.includes(p.label) && nextLabels.length < VISION_MAX_CONCEPTS) {
        nextLabels.push(p.label);
      }
    }
    this.conceptLabels = nextLabels;
    this.bootstrapClassifier(6, 0.1);
    this.learningUpdates += 1;
  }

  // --- Neural Lab Layer Hooks ---
  public pushUndo(): void {
    this.undoStack.push({
      w1: new Float32Array(this.w1),
      b1: new Float32Array(this.b1),
      w2: new Float32Array(this.w2),
      b2: new Float32Array(this.b2),
    });
    if (this.undoStack.length > 5) this.undoStack.shift();
  }

  public undo(): boolean {
    const prev = this.undoStack.pop();
    if (!prev) return false;
    this.w1.set(prev.w1);
    this.b1.set(prev.b1);
    this.w2.set(prev.w2);
    this.b2.set(prev.b2);
    return true;
  }

  public getUndoDepth(): number {
    return this.undoStack.length;
  }

  public getLayerSlice(layerId: string): Float32Array | null {
    if (layerId === 'vision_w1') return this.w1;
    if (layerId === 'vision_w2') return this.w2;
    return null;
  }

  public serialize(): SerializedVisionBrain {
    return {
      version: 2,
      w1: Array.from(this.w1),
      b1: Array.from(this.b1),
      w2: Array.from(this.w2),
      b2: Array.from(this.b2),
      conceptLabels: [...this.conceptLabels],
      frozenLayers: Array.from(this.frozenLayers),
      learningUpdates: this.learningUpdates,
      taughtPrototypes: this.taughtPrototypes,
    };
  }

  public deserialize(data: unknown): boolean {
    if (!data || typeof data !== 'object') return false;
    const d = data as Partial<SerializedVisionBrain>;
    if (
      !Array.isArray(d.w1) ||
      d.w1.length !== this.w1.length ||
      !Array.isArray(d.w2) ||
      d.w2.length !== this.w2.length
    ) {
      return false;
    }
    this.w1.set(d.w1);
    if (Array.isArray(d.b1) && d.b1.length === this.b1.length) this.b1.set(d.b1);
    this.w2.set(d.w2);
    if (Array.isArray(d.b2) && d.b2.length === this.b2.length) this.b2.set(d.b2);
    this.conceptLabels =
      Array.isArray(d.conceptLabels) && d.conceptLabels.length >= BUILTIN_DOODLE_CONCEPTS.length
        ? d.conceptLabels.slice(0, VISION_MAX_CONCEPTS)
        : [...BUILTIN_DOODLE_CONCEPTS];
    this.frozenLayers = new Set(Array.isArray(d.frozenLayers) ? d.frozenLayers : []);
    this.learningUpdates = Number(d.learningUpdates) || 0;
    this.taughtPrototypes = Array.isArray(d.taughtPrototypes)
      ? d.taughtPrototypes.map((p) => ({
          ...p,
          sampleCount: p.sampleCount ?? 1,
        }))
      : [];
    return true;
  }

  public resetToNewborn(): void {
    this.frozenLayers.clear();
    this.taughtPrototypes = [];
    this.conceptLabels = [...BUILTIN_DOODLE_CONCEPTS];
    this.undoStack = [];
    this.initWeights(55319);
    this.bootstrapClassifier(6);
  }
}
