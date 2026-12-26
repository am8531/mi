/**
 * Real-Time Autonomous Sketchbook Drawing Engine (`miAutoSketcher.ts`)
 * -------------------------------------------------------------------
 * Gives Mi 19 procedural Project Carousel sketchbook doodles that she can sketch
 * live stroke-by-stroke onto the easel or floor canvas while tracking the live pen
 * tip with her 3D gaze and floating right orb-hand.
 *
 * Pure helpers (`selectAutonomousDoodle`, `resolveAutoSketchPlacement`,
 * `buildDoodleStrokes`) are 100% deterministic and unit-tested without DOM/WebGL.
 */

import type { CanvasTarget, GardenWeather, TimeOfDay, WorldProp } from '../types';
import { worldStore } from '../store/worldStore';
import {
  CAROUSEL_ANCHORS,
  CAROUSEL_STATIC_COLLIDERS,
  CAROUSEL_WALKABLE_RADIUS,
  carouselLiveRef,
} from '../store/carouselStore';
import { worldEditStore, type BuiltInGroundPropId } from '../store/worldEditStore';
import { miConfigRef } from '../config/miTuneConfig';
import {
  computeGroundPatchStandPoint,
  groundPatchPoolStore,
  type MeadowObstacleFootprint,
} from '../world/miGroundCanvasPool';
import { canvasNormToWorld, resolveMoveTarget } from '../utils/navigation';
import { soundEngine } from '../audio/soundEngine';
import { miBuiltInCortex } from '../brain/miBuiltInCortex';
import { miEmotionState } from '../brain/miEmotionState';
import { miWorkingMemory } from '../brain/miWorkingMemory';
import { miMindStream } from '../brain/miMindStream';
import { pickFreshFromPool } from '../brain/miDialogueBank';
import { miAgencyEngine } from '../brain/miAgencyEngine';
import { miGameStateEngine } from '../brain/miGameStateEngine';

const INK_DARK = '#1E2442';
const INK_WARM_CORAL = '#c45335';
const INK_SOFT_BLUE = '#3b5f8a';
const INK_SAGE = '#42634c';
const INK_OCHRE = '#b88635';
const INK_PLUM = '#6c4f7a';

export type AutoDoodleId =
  // Nature & Sky (7)
  | 'sun'
  | 'crescent_moon_and_stars'
  | 'cloud_with_rain'
  | 'wildflower'
  | 'butterfly'
  | 'swirling_breeze'
  | 'tiny_tree'
  // World & Cozy (8)
  | 'teacup_with_steam'
  | 'carousel_roof'
  | 'origami_boat'
  | 'tiny_house'
  | 'music_notes'
  | 'little_cat'
  | 'tiny_crown'
  | 'shooting_star'
  // Mood-Specific (4)
  | 'sparkle_doodle'
  | 'sleepy_zzz_moon'
  | 'tiny_heart_doodle'
  | 'grumpy_spiral_cloud';

export interface AutoSketchStroke {
  points: [number, number][];
  color: string;
  width: number;
}

export interface AutoDoodleDef {
  id: AutoDoodleId;
  label: string;
  shortName: string;
  category: 'nature' | 'cozy' | 'mood';
  buildStrokes: (seed: number) => AutoSketchStroke[];
}

export interface SketchRegion {
  x0: number;
  y0: number;
  size: number;
}

export const USER_DRAW_PROTECTION_MS = 90_000;

const SUB_QUADRANTS: readonly SketchRegion[] = [
  { x0: 0.1, y0: 0.1, size: 0.36 },
  { x0: 0.54, y0: 0.1, size: 0.36 },
  { x0: 0.1, y0: 0.54, size: 0.36 },
  { x0: 0.54, y0: 0.54, size: 0.36 },
];

const FULL_CENTER_REGION: SketchRegion = { x0: 0.18, y0: 0.18, size: 0.64 };

function makeRand(seed: number): () => number {
  let s = (seed >>> 0) || 1337;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function clamp01(v: number): number {
  return v < 0.03 ? 0.03 : v > 0.97 ? 0.97 : v;
}

function jitterPath(
  pts: [number, number][],
  rand: () => number,
  amp = 0.008,
): [number, number][] {
  return pts.map(([x, y]) => [
    clamp01(x + (rand() - 0.5) * amp),
    clamp01(y + (rand() - 0.5) * amp),
  ]);
}

function arcPts(
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  a0: number,
  a1: number,
  steps = 16,
): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 0; i <= steps; i++) {
    const a = a0 + ((a1 - a0) * i) / steps;
    out.push([cx + Math.cos(a) * rx, cy + Math.sin(a) * ry]);
  }
  return out;
}

function starPts(
  cx: number,
  cy: number,
  rOuter: number,
  rInner: number,
  points = 5,
): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 0; i <= points * 2; i++) {
    const r = i % 2 === 0 ? rOuter : rInner;
    const a = -Math.PI / 2 + (i * Math.PI) / points;
    out.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r]);
  }
  return out;
}

export const AUTO_DOODLE_CATALOG: readonly AutoDoodleDef[] = [
  // ── Nature & Sky (7) ──────────────────────────────────────────────
  {
    id: 'sun',
    label: 'a warm sketchbook sun',
    shortName: 'sun',
    category: 'nature',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      const strokes: AutoSketchStroke[] = [
        { points: jitterPath(arcPts(0.5, 0.5, 0.19, 0.19, 0, Math.PI * 2, 22), r), color: INK_OCHRE, width: 1.1 },
      ];
      for (let i = 0; i < 8; i++) {
        const a = (i * Math.PI) / 4;
        const inner = 0.25;
        const outer = i % 2 === 0 ? 0.42 : 0.35;
        strokes.push({
          points: jitterPath(
            [
              [0.5 + Math.cos(a) * inner, 0.5 + Math.sin(a) * inner],
              [0.5 + Math.cos(a) * outer, 0.5 + Math.sin(a) * outer],
            ],
            r,
          ),
          color: i % 2 === 0 ? INK_DARK : INK_OCHRE,
          width: 0.95,
        });
      }
      strokes.push({
        points: jitterPath(arcPts(0.5, 0.52, 0.08, 0.06, 0.2, Math.PI - 0.2, 8), r, 0.004),
        color: INK_DARK,
        width: 0.85,
      });
      return strokes;
    },
  },
  {
    id: 'crescent_moon_and_stars',
    label: 'a crescent moon and stars',
    shortName: 'crescent moon',
    category: 'nature',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      return [
        { points: jitterPath(arcPts(0.46, 0.5, 0.26, 0.26, 0.65, Math.PI * 2 - 0.65, 20), r), color: INK_DARK, width: 1.1 },
        { points: jitterPath(arcPts(0.57, 0.46, 0.21, 0.21, 1.05, Math.PI * 2 - 1.05, 16), r), color: INK_DARK, width: 1.0 },
        { points: jitterPath(starPts(0.75, 0.28, 0.08, 0.03, 4), r, 0.005), color: INK_OCHRE, width: 0.85 },
        { points: jitterPath(starPts(0.78, 0.56, 0.055, 0.02, 4), r, 0.004), color: INK_SOFT_BLUE, width: 0.8 },
        { points: jitterPath(starPts(0.64, 0.74, 0.05, 0.02, 4), r, 0.004), color: INK_OCHRE, width: 0.8 },
      ];
    },
  },
  {
    id: 'cloud_with_rain',
    label: 'a raincloud with soft drops',
    shortName: 'raincloud',
    category: 'nature',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      const cloud: [number, number][] = [
        [0.24, 0.54],
        ...arcPts(0.32, 0.44, 0.12, 0.11, Math.PI, Math.PI * 1.95, 8),
        ...arcPts(0.5, 0.36, 0.15, 0.14, Math.PI * 1.05, Math.PI * 1.95, 10),
        ...arcPts(0.68, 0.44, 0.12, 0.1, Math.PI * 1.1, Math.PI * 2.1, 8),
        [0.74, 0.54],
        [0.24, 0.54],
      ];
      return [
        { points: jitterPath(cloud, r), color: INK_DARK, width: 1.1 },
        { points: jitterPath([[0.34, 0.62], [0.3, 0.74]], r), color: INK_SOFT_BLUE, width: 0.9 },
        { points: jitterPath([[0.48, 0.63], [0.44, 0.77]], r), color: INK_SOFT_BLUE, width: 0.9 },
        { points: jitterPath([[0.62, 0.62], [0.58, 0.75]], r), color: INK_SOFT_BLUE, width: 0.9 },
        { points: jitterPath([[0.41, 0.72], [0.38, 0.82]], r), color: INK_SOFT_BLUE, width: 0.8 },
      ];
    },
  },
  {
    id: 'wildflower',
    label: 'a meadow wildflower',
    shortName: 'wildflower',
    category: 'nature',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      const strokes: AutoSketchStroke[] = [
        { points: jitterPath([[0.5, 0.88], [0.49, 0.68], [0.51, 0.48]], r), color: INK_SAGE, width: 1.05 },
        { points: jitterPath([[0.5, 0.72], [0.36, 0.64], [0.44, 0.74]], r), color: INK_SAGE, width: 0.9 },
        { points: jitterPath([[0.5, 0.68], [0.65, 0.6], [0.57, 0.71]], r), color: INK_SAGE, width: 0.9 },
        { points: jitterPath(arcPts(0.5, 0.36, 0.065, 0.065, 0, Math.PI * 2, 14), r), color: INK_OCHRE, width: 1.0 },
      ];
      for (let i = 0; i < 5; i++) {
        const a = (i * Math.PI * 2) / 5 - Math.PI / 2;
        const px = 0.5 + Math.cos(a) * 0.13;
        const py = 0.36 + Math.sin(a) * 0.13;
        strokes.push({
          points: jitterPath(arcPts(px, py, 0.065, 0.065, 0, Math.PI * 2, 10), r, 0.006),
          color: i % 2 === 0 ? INK_DARK : INK_WARM_CORAL,
          width: 0.9,
        });
      }
      return strokes;
    },
  },
  {
    id: 'butterfly',
    label: 'a fluttering paper butterfly',
    shortName: 'butterfly',
    category: 'nature',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      return [
        { points: jitterPath([[0.5, 0.34], [0.5, 0.68]], r), color: INK_DARK, width: 1.15 },
        { points: jitterPath([[0.5, 0.36], [0.43, 0.24]], r), color: INK_DARK, width: 0.8 },
        { points: jitterPath([[0.5, 0.36], [0.57, 0.24]], r), color: INK_DARK, width: 0.8 },
        {
          points: jitterPath([[0.5, 0.44], [0.24, 0.26], [0.18, 0.46], [0.34, 0.54], [0.5, 0.5]], r),
          color: INK_SOFT_BLUE,
          width: 1.0,
        },
        {
          points: jitterPath([[0.5, 0.44], [0.76, 0.26], [0.82, 0.46], [0.66, 0.54], [0.5, 0.5]], r),
          color: INK_SOFT_BLUE,
          width: 1.0,
        },
        {
          points: jitterPath([[0.5, 0.54], [0.28, 0.6], [0.32, 0.74], [0.47, 0.66]], r),
          color: INK_DARK,
          width: 0.95,
        },
        {
          points: jitterPath([[0.5, 0.54], [0.72, 0.6], [0.68, 0.74], [0.53, 0.66]], r),
          color: INK_DARK,
          width: 0.95,
        },
      ];
    },
  },
  {
    id: 'swirling_breeze',
    label: 'a swirling meadow breeze',
    shortName: 'swirling breeze',
    category: 'nature',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      const swirl1: [number, number][] = [
        [0.14, 0.44],
        [0.36, 0.4],
        [0.6, 0.42],
        ...arcPts(0.68, 0.34, 0.08, 0.08, Math.PI * 0.5, -Math.PI * 1.15, 12),
      ];
      const swirl2: [number, number][] = [
        [0.2, 0.6],
        [0.45, 0.58],
        [0.72, 0.6],
        ...arcPts(0.76, 0.67, 0.07, 0.07, -Math.PI * 0.5, Math.PI * 1.15, 12),
      ];
      return [
        { points: jitterPath(swirl1, r), color: INK_SOFT_BLUE, width: 1.05 },
        { points: jitterPath(swirl2, r), color: INK_DARK, width: 1.0 },
        { points: jitterPath([[0.28, 0.32], [0.46, 0.3], [0.52, 0.25]], r), color: INK_SAGE, width: 0.85 },
      ];
    },
  },
  {
    id: 'tiny_tree',
    label: 'a tiny storybook tree',
    shortName: 'tiny tree',
    category: 'nature',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      return [
        { points: jitterPath([[0.46, 0.86], [0.47, 0.56], [0.53, 0.56], [0.54, 0.86]], r), color: INK_DARK, width: 1.1 },
        { points: jitterPath(arcPts(0.5, 0.38, 0.22, 0.2, 0, Math.PI * 2, 18), r), color: INK_SAGE, width: 1.05 },
        { points: jitterPath(arcPts(0.36, 0.44, 0.13, 0.12, 0.4, Math.PI * 1.85, 12), r), color: INK_DARK, width: 0.9 },
        { points: jitterPath(arcPts(0.64, 0.44, 0.13, 0.12, -1.2, Math.PI * 0.7, 12), r), color: INK_DARK, width: 0.9 },
        { points: jitterPath([[0.3, 0.86], [0.7, 0.86]], r), color: INK_DARK, width: 0.85 },
      ];
    },
  },

  // ── World & Cozy (8) ──────────────────────────────────────────────
  {
    id: 'teacup_with_steam',
    label: 'a warm teacup with steam',
    shortName: 'teacup',
    category: 'cozy',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      return [
        { points: jitterPath([[0.26, 0.46], [0.7, 0.46]], r), color: INK_DARK, width: 1.05 },
        {
          points: jitterPath([[0.26, 0.46], [0.3, 0.72], [0.48, 0.76], [0.66, 0.72], [0.7, 0.46]], r),
          color: INK_DARK,
          width: 1.1,
        },
        { points: jitterPath(arcPts(0.7, 0.58, 0.1, 0.085, -Math.PI * 0.5, Math.PI * 0.5, 10), r), color: INK_DARK, width: 0.95 },
        { points: jitterPath([[0.2, 0.79], [0.76, 0.79]], r), color: INK_WARM_CORAL, width: 0.9 },
        { points: jitterPath([[0.4, 0.39], [0.37, 0.3], [0.43, 0.22]], r), color: INK_SOFT_BLUE, width: 0.8 },
        { points: jitterPath([[0.56, 0.39], [0.53, 0.3], [0.59, 0.21]], r), color: INK_SOFT_BLUE, width: 0.8 },
      ];
    },
  },
  {
    id: 'carousel_roof',
    label: 'the striped carousel tent',
    shortName: 'carousel',
    category: 'cozy',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      return [
        { points: jitterPath([[0.2, 0.46], [0.5, 0.2], [0.8, 0.46], [0.2, 0.46]], r), color: INK_WARM_CORAL, width: 1.1 },
        { points: jitterPath([[0.5, 0.2], [0.5, 0.12], [0.58, 0.15], [0.5, 0.18]], r), color: INK_DARK, width: 0.9 },
        { points: jitterPath([[0.36, 0.46], [0.5, 0.2], [0.64, 0.46]], r), color: INK_DARK, width: 0.85 },
        { points: jitterPath([[0.28, 0.46], [0.28, 0.78]], r), color: INK_DARK, width: 0.95 },
        { points: jitterPath([[0.5, 0.46], [0.5, 0.78]], r), color: INK_OCHRE, width: 0.95 },
        { points: jitterPath([[0.72, 0.46], [0.72, 0.78]], r), color: INK_DARK, width: 0.95 },
        { points: jitterPath([[0.18, 0.78], [0.82, 0.78]], r), color: INK_DARK, width: 1.1 },
      ];
    },
  },
  {
    id: 'origami_boat',
    label: 'a folded origami paper boat',
    shortName: 'paper boat',
    category: 'cozy',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      return [
        { points: jitterPath([[0.16, 0.56], [0.84, 0.56], [0.7, 0.72], [0.3, 0.72], [0.16, 0.56]], r), color: INK_DARK, width: 1.1 },
        { points: jitterPath([[0.34, 0.56], [0.5, 0.26], [0.66, 0.56]], r), color: INK_DARK, width: 1.05 },
        { points: jitterPath([[0.5, 0.26], [0.5, 0.56]], r), color: INK_SOFT_BLUE, width: 0.85 },
        { points: jitterPath([[0.18, 0.8], [0.34, 0.77], [0.5, 0.81], [0.66, 0.77], [0.82, 0.8]], r), color: INK_SOFT_BLUE, width: 0.9 },
      ];
    },
  },
  {
    id: 'tiny_house',
    label: 'a cozy little cottage',
    shortName: 'tiny house',
    category: 'cozy',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      return [
        { points: jitterPath([[0.22, 0.48], [0.5, 0.22], [0.78, 0.48]], r), color: INK_WARM_CORAL, width: 1.15 },
        { points: jitterPath([[0.28, 0.48], [0.28, 0.82], [0.72, 0.82], [0.72, 0.48]], r), color: INK_DARK, width: 1.05 },
        { points: jitterPath([[0.44, 0.82], [0.44, 0.62], [0.56, 0.62], [0.56, 0.82]], r), color: INK_DARK, width: 0.9 },
        { points: jitterPath([[0.34, 0.56], [0.4, 0.56], [0.4, 0.63], [0.34, 0.63], [0.34, 0.56]], r), color: INK_SOFT_BLUE, width: 0.85 },
        { points: jitterPath([[0.64, 0.34], [0.64, 0.24], [0.7, 0.24], [0.7, 0.4]], r), color: INK_DARK, width: 0.85 },
      ];
    },
  },
  {
    id: 'music_notes',
    label: 'floating chime notes',
    shortName: 'music notes',
    category: 'cozy',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      return [
        { points: jitterPath(arcPts(0.32, 0.68, 0.065, 0.05, 0, Math.PI * 2, 12), r), color: INK_DARK, width: 1.05 },
        { points: jitterPath(arcPts(0.58, 0.62, 0.065, 0.05, 0, Math.PI * 2, 12), r), color: INK_DARK, width: 1.05 },
        { points: jitterPath([[0.38, 0.67], [0.38, 0.34], [0.64, 0.28], [0.64, 0.61]], r), color: INK_DARK, width: 1.05 },
        { points: jitterPath([[0.38, 0.42], [0.64, 0.36]], r), color: INK_PLUM, width: 0.9 },
        { points: jitterPath(arcPts(0.78, 0.46, 0.045, 0.035, 0, Math.PI * 2, 10), r), color: INK_SOFT_BLUE, width: 0.9 },
        { points: jitterPath([[0.82, 0.45], [0.82, 0.24], [0.89, 0.28]], r), color: INK_SOFT_BLUE, width: 0.9 },
      ];
    },
  },
  {
    id: 'little_cat',
    label: 'a sleepy little cat',
    shortName: 'little cat',
    category: 'cozy',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      return [
        {
          points: jitterPath(
            [
              [0.32, 0.44],
              [0.34, 0.24],
              [0.44, 0.36],
              [0.56, 0.36],
              [0.66, 0.24],
              [0.68, 0.44],
              ...arcPts(0.5, 0.54, 0.2, 0.18, -0.35, Math.PI + 0.35, 16),
            ],
            r,
          ),
          color: INK_DARK,
          width: 1.1,
        },
        { points: jitterPath([[0.41, 0.5], [0.45, 0.5]], r, 0.003), color: INK_DARK, width: 1.0 },
        { points: jitterPath([[0.55, 0.5], [0.59, 0.5]], r, 0.003), color: INK_DARK, width: 1.0 },
        { points: jitterPath([[0.46, 0.58], [0.5, 0.61], [0.54, 0.58]], r, 0.003), color: INK_WARM_CORAL, width: 0.9 },
        { points: jitterPath([[0.22, 0.54], [0.34, 0.55]], r), color: INK_DARK, width: 0.8 },
        { points: jitterPath([[0.66, 0.55], [0.78, 0.54]], r), color: INK_DARK, width: 0.8 },
      ];
    },
  },
  {
    id: 'tiny_crown',
    label: 'a tiny paper crown',
    shortName: 'tiny crown',
    category: 'cozy',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      return [
        {
          points: jitterPath(
            [[0.22, 0.68], [0.24, 0.36], [0.38, 0.52], [0.5, 0.3], [0.62, 0.52], [0.76, 0.36], [0.78, 0.68], [0.22, 0.68]],
            r,
          ),
          color: INK_OCHRE,
          width: 1.15,
        },
        { points: jitterPath([[0.24, 0.62], [0.76, 0.62]], r), color: INK_DARK, width: 0.9 },
        { points: jitterPath(arcPts(0.5, 0.26, 0.03, 0.03, 0, Math.PI * 2, 8), r, 0.003), color: INK_WARM_CORAL, width: 0.85 },
      ];
    },
  },
  {
    id: 'shooting_star',
    label: 'a bright shooting star',
    shortName: 'shooting star',
    category: 'cozy',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      return [
        { points: jitterPath(starPts(0.68, 0.34, 0.14, 0.058, 5), r, 0.006), color: INK_OCHRE, width: 1.1 },
        { points: jitterPath([[0.54, 0.44], [0.34, 0.58], [0.16, 0.72]], r), color: INK_SOFT_BLUE, width: 1.0 },
        { points: jitterPath([[0.52, 0.36], [0.26, 0.52]], r), color: INK_DARK, width: 0.85 },
        { points: jitterPath([[0.58, 0.5], [0.34, 0.74]], r), color: INK_DARK, width: 0.85 },
      ];
    },
  },

  // ── Mood-Specific (4) ─────────────────────────────────────────────
  {
    id: 'sparkle_doodle',
    label: 'a cluster of happy sparkles',
    shortName: 'sparkles',
    category: 'mood',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      return [
        { points: jitterPath(starPts(0.46, 0.46, 0.22, 0.06, 4), r, 0.005), color: INK_OCHRE, width: 1.1 },
        { points: jitterPath(starPts(0.74, 0.32, 0.1, 0.032, 4), r, 0.004), color: INK_DARK, width: 0.9 },
        { points: jitterPath(starPts(0.28, 0.7, 0.095, 0.03, 4), r, 0.004), color: INK_SOFT_BLUE, width: 0.9 },
        { points: jitterPath(starPts(0.7, 0.7, 0.075, 0.025, 4), r, 0.004), color: INK_WARM_CORAL, width: 0.85 },
      ];
    },
  },
  {
    id: 'sleepy_zzz_moon',
    label: 'a sleepy moon with tiny Zzzs',
    shortName: 'sleepy moon',
    category: 'mood',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      return [
        { points: jitterPath(arcPts(0.4, 0.56, 0.2, 0.2, 0.65, Math.PI * 2 - 0.65, 18), r), color: INK_PLUM, width: 1.1 },
        { points: jitterPath(arcPts(0.49, 0.52, 0.16, 0.16, 1.0, Math.PI * 2 - 1.0, 14), r), color: INK_PLUM, width: 0.95 },
        // Small Z
        { points: jitterPath([[0.58, 0.44], [0.68, 0.44], [0.58, 0.54], [0.68, 0.54]], r, 0.004), color: INK_DARK, width: 0.9 },
        // Higher Z
        { points: jitterPath([[0.68, 0.28], [0.8, 0.28], [0.68, 0.4], [0.8, 0.4]], r, 0.004), color: INK_SOFT_BLUE, width: 0.95 },
      ];
    },
  },
  {
    id: 'tiny_heart_doodle',
    label: 'a tiny sketched heart',
    shortName: 'tiny heart',
    category: 'mood',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      const pts: [number, number][] = [];
      for (let i = 0; i <= 28; i++) {
        const t = (i / 28) * Math.PI * 2;
        const x = 0.5 + (16 * Math.pow(Math.sin(t), 3)) * 0.017;
        const y =
          0.48 -
          (13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t)) * 0.017;
        pts.push([x, y]);
      }
      return [
        { points: jitterPath(pts, r, 0.006), color: INK_WARM_CORAL, width: 1.15 },
        { points: jitterPath(starPts(0.76, 0.28, 0.06, 0.022, 4), r, 0.004), color: INK_DARK, width: 0.8 },
      ];
    },
  },
  {
    id: 'grumpy_spiral_cloud',
    label: 'a grumpy spiral cloud',
    shortName: 'grumpy spiral',
    category: 'mood',
    buildStrokes: (seed) => {
      const r = makeRand(seed);
      const spiral: [number, number][] = [];
      for (let i = 0; i <= 34; i++) {
        const t = (i / 34) * Math.PI * 5.2;
        const rad = 0.02 + (i / 34) * 0.26;
        spiral.push([0.5 + Math.cos(t) * rad, 0.48 + Math.sin(t) * rad * 0.85]);
      }
      return [
        { points: jitterPath(spiral, r, 0.009), color: INK_DARK, width: 1.15 },
        // Little lightning zig underneath
        { points: jitterPath([[0.48, 0.68], [0.43, 0.78], [0.51, 0.78], [0.46, 0.89]], r, 0.005), color: INK_PLUM, width: 0.95 },
      ];
    },
  },
];

export const AUTO_DOODLE_MAP: Record<AutoDoodleId, AutoDoodleDef> = Object.fromEntries(
  AUTO_DOODLE_CATALOG.map((d) => [d.id, d]),
) as Record<AutoDoodleId, AutoDoodleDef>;

/** Maps normalized doodle strokes [0..1] into a target sub-region on the canvas. */
export function buildDoodleStrokesInRegion(
  doodleId: AutoDoodleId,
  region: SketchRegion,
  seed = 101,
): AutoSketchStroke[] {
  const def = AUTO_DOODLE_MAP[doodleId] ?? AUTO_DOODLE_CATALOG[0];
  const raw = def.buildStrokes(seed);
  return raw.map((s) => ({
    color: s.color,
    width: s.width,
    points: s.points.map(([nx, ny]) => [
      clamp01(region.x0 + nx * region.size),
      clamp01(region.y0 + ny * region.size),
    ]),
  }));
}

export interface AutoDoodleSelectionContext {
  grudgeScore: number;
  affection: number;
  timeOfDay: TimeOfDay | 'dawn' | 'day' | 'dusk' | 'night';
  weather: GardenWeather;
  dominantTrait?: string;
  recentDoodleIds: readonly AutoDoodleId[];
  rng?: () => number;
}

/**
 * Pure mood- & context-aware doodle selector:
 * - High grudge (> 0.4) strongly favors `grumpy_spiral_cloud`.
 * - Night / twilight favors `crescent_moon_and_stars`, `sleepy_zzz_moon`, `shooting_star`.
 * - Drizzle favors `cloud_with_rain`, `origami_boat`, `teacup_with_steam`.
 * - `tiny_heart_doodle` is ONLY eligible when `affection >= 0.55` AND `grudgeScore === 0`.
 * - Avoids the last 4 drawn doodles.
 */
export function selectAutonomousDoodle(ctx: AutoDoodleSelectionContext): AutoDoodleDef {
  const rand = ctx.rng ?? Math.random;

  if (ctx.grudgeScore > 0.4 && rand() < 0.78) {
    return AUTO_DOODLE_MAP.grumpy_spiral_cloud;
  }

  const recentSet = new Set(ctx.recentDoodleIds.slice(-4));
  const isNight = ctx.timeOfDay === 'twilight' || ctx.timeOfDay === 'night';
  const isRain = ctx.weather === 'drizzle';
  const heartEligible = ctx.affection >= 0.55 && ctx.grudgeScore === 0;

  const weighted: Array<{ def: AutoDoodleDef; weight: number }> = [];
  for (const def of AUTO_DOODLE_CATALOG) {
    if (def.id === 'tiny_heart_doodle' && !heartEligible) continue;
    if (def.id === 'grumpy_spiral_cloud' && ctx.grudgeScore <= 0.35) continue;

    let w = 1.0;
    if (recentSet.has(def.id)) w *= 0.14;

    if (isNight) {
      if (
        def.id === 'crescent_moon_and_stars' ||
        def.id === 'sleepy_zzz_moon' ||
        def.id === 'shooting_star'
      ) {
        w *= 3.4;
      } else if (def.id === 'sun') {
        w *= 0.25;
      }
    }
    if (isRain) {
      if (
        def.id === 'cloud_with_rain' ||
        def.id === 'origami_boat' ||
        def.id === 'teacup_with_steam'
      ) {
        w *= 2.8;
      }
    }
    if (ctx.dominantTrait === 'playful' || ctx.dominantTrait === 'mischievous') {
      if (def.id === 'little_cat' || def.id === 'tiny_crown' || def.id === 'carousel_roof' || def.id === 'sparkle_doodle') {
        w *= 2.0;
      }
    }
    if (ctx.dominantTrait === 'dreamy') {
      if (def.id === 'swirling_breeze' || def.id === 'butterfly' || def.id === 'shooting_star') {
        w *= 1.9;
      }
    }
    if (ctx.dominantTrait === 'tender' && heartEligible && def.id === 'tiny_heart_doodle') {
      w *= 1.8;
    }

    weighted.push({ def, weight: Math.max(0.05, w) });
  }

  let total = 0;
  for (const item of weighted) total += item.weight;
  let roll = rand() * total;
  for (const item of weighted) {
    roll -= item.weight;
    if (roll <= 0) return item.def;
  }
  return weighted[weighted.length - 1]?.def ?? AUTO_DOODLE_CATALOG[0];
}

export interface AutoSketchPlacementInput {
  preferredCanvas?: CanvasTarget;
  easelHidden: boolean;
  easelHasInk: boolean;
  floorHasInk: boolean;
  easelLastUserDrawAt: number;
  floorLastUserDrawAt: number;
  allowMiClearOldSketches: boolean;
  quadrantCursor: number;
  nowMs: number;
}

export interface AutoSketchPlacement {
  canvas: CanvasTarget;
  region: SketchRegion;
  clearFirst: boolean;
  nextQuadrantCursor: number;
}

/**
 * Pure user-artwork protection & canvas placement resolver:
 * - Never clears or overwrites a canvas the user drew on within 90 seconds.
 * - Switches to the other canvas if the preferred one has fresh user artwork.
 * - When `allowMiClearOldSketches` is OFF (default), draws into a fresh sub-quadrant
 *   if the canvas already has ink instead of wiping it.
 */
export function resolveAutoSketchPlacement(
  input: AutoSketchPlacementInput,
): AutoSketchPlacement {
  const easelRecentUser =
    input.easelLastUserDrawAt > 0 &&
    input.nowMs - input.easelLastUserDrawAt < USER_DRAW_PROTECTION_MS;
  const floorRecentUser =
    input.floorLastUserDrawAt > 0 &&
    input.nowMs - input.floorLastUserDrawAt < USER_DRAW_PROTECTION_MS;

  let canvas: CanvasTarget = input.preferredCanvas ?? (input.easelHidden ? 'floor' : 'easel');
  if (canvas === 'easel' && input.easelHidden) {
    canvas = 'floor';
  }

  // When sketching autonomously (no explicit preferredCanvas) and the easel already has a drawing,
  // switch to a fresh non-overlapping floor patch instead of piling doodles on top of the easel!
  if (!input.preferredCanvas && canvas === 'easel' && input.easelHasInk) {
    canvas = 'floor';
  }

  // Respect fresh user artwork (< 90s): switch to the other free canvas when possible
  if (canvas === 'easel' && easelRecentUser && !floorRecentUser) {
    canvas = 'floor';
  } else if (canvas === 'floor' && floorRecentUser && !easelRecentUser && !input.easelHidden) {
    canvas = 'easel';
  }

  const chosenHasInk = canvas === 'easel' ? input.easelHasInk : input.floorHasInk;
  const chosenRecentUser = canvas === 'easel' ? easelRecentUser : floorRecentUser;

  if (!chosenHasInk) {
    return {
      canvas,
      region: FULL_CENTER_REGION,
      clearFirst: false,
      nextQuadrantCursor: input.quadrantCursor,
    };
  }

  if (input.allowMiClearOldSketches && !chosenRecentUser) {
    return {
      canvas,
      region: FULL_CENTER_REGION,
      clearFirst: true,
      nextQuadrantCursor: input.quadrantCursor,
    };
  }

  const qIdx = ((input.quadrantCursor % SUB_QUADRANTS.length) + SUB_QUADRANTS.length) % SUB_QUADRANTS.length;
  return {
    canvas,
    region: SUB_QUADRANTS[qIdx],
    clearFirst: false,
    nextQuadrantCursor: input.quadrantCursor + 1,
  };
}

function sleepAbortable(ms: number, signal: AbortSignal): Promise<boolean> {
  return new Promise((resolve) => {
    if (signal.aborted) {
      resolve(false);
      return;
    }
    const timer = window.setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve(true);
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      resolve(false);
    };
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

const FINISH_REMARKS_WARM = [
  'mm... i drew {doodle} on the {canvas}.',
  'left a tiny sketch of {doodle} for you.',
  'there... {doodle} felt right in ink.',
  'just finished sketching {doodle} on the {canvas}.',
];

const FINISH_REMARKS_SHY = [
  'ah... i was only doodling {doodle}...',
  'it is a little crooked, but... {doodle}.',
  'i felt like drawing {doodle} quietly.',
];

const FINISH_REMARKS_GRUMPY = [
  'hmph. i drew {doodle}.',
  '...just a grumpy cloud on the {canvas}.',
  'needed to scribble {doodle} out of my head.',
];

export function collectLiveSketchObstacles(props: readonly WorldProp[]): MeadowObstacleFootprint[] {
  const obstacles: MeadowObstacleFootprint[] = [];
  if (carouselLiveRef.enabled) {
    for (const c of CAROUSEL_STATIC_COLLIDERS) {
      const extraPad = c.id === 'shell_cups' ? 0.95 : 0.35;
      obstacles.push({ x: c.x, z: c.z, radius: c.radius + extraPad });
    }
    obstacles.push({
      x: CAROUSEL_ANCHORS.ticTacToe[0],
      z: CAROUSEL_ANCHORS.ticTacToe[2],
      radius: 1.45,
    });
    for (const p of props) {
      obstacles.push({ x: p.position[0], z: p.position[2], radius: 0.75 });
    }
    return obstacles;
  }
  const builtIns: ReadonlyArray<readonly [BuiltInGroundPropId, number]> = [
    ['bench', 1.35],
    ['gazebo', 1.6],
    ['tree', 1.45],
    ['puddle', 1.35],
    ['easel', 1.15],
    ['carousel', 1.1],
    ['garden', 1.15],
    ['picnic', 1.45],
    ['chimes', 0.95],
    ['pinwheel', 0.85],
    ['telescope', 0.95],
    ['blocks_pile', 0.9],
  ];
  for (const [id, radius] of builtIns) {
    const tr = worldEditStore.getBuiltInTransform(id);
    if (!tr.hidden) obstacles.push({ x: tr.x, z: tr.z, radius });
  }
  for (const p of props) {
    obstacles.push({ x: p.position[0], z: p.position[2], radius: 0.75 });
  }
  return obstacles;
}

class MiAutoSketcher {
  private activeController: AbortController | null = null;
  private sketching = false;
  private recentDoodleIds: AutoDoodleId[] = [];
  private quadrantCursor = 0;
  private seedCounter = 42;
  private lastFinishedAt = 0;

  public isSketching(): boolean {
    return this.sketching;
  }

  public getLastFinishedAt(): number {
    return this.lastFinishedAt;
  }

  public cancel(): void {
    if (this.activeController) {
      this.activeController.abort();
      this.activeController = null;
    }
    if (this.sketching) {
      this.sketching = false;
      this.cleanupAnim();
    }
  }

  private cleanupAnim(): void {
    worldStore.anim.isDrawing = false;
    worldStore.anim.drawingCanvas = null;
    worldStore.anim.handDrawWorldPos = null;
    if (worldStore.anim.soloActionPose === 'sketching') {
      worldStore.anim.soloActionPose = 'none';
    }
    if (worldStore.anim.heldProp === 'brush') {
      worldStore.anim.heldProp = 'none';
      if (worldStore.getState().heldProp === 'brush') {
        worldStore.equipHeldProp('none', 'companion');
      }
    }
  }

  /**
   * Walks Mi to the easel or floor canvas and progressively draws a mood-matched
   * sketchbook doodle in real time while tracking the live pen tip with her gaze & hand.
   */
  public async runAutoSketch(options?: {
    preferredCanvas?: CanvasTarget;
    forced?: boolean;
    externalSignal?: AbortSignal;
    preferNear?: readonly [number, number] | null;
  }): Promise<{ completed: boolean; doodleLabel: string | null; canvas: CanvasTarget | null }> {
    if (this.sketching) {
      this.cancel();
    }
    const st = worldStore.getState();
    if (!options?.forced) {
      if (!miConfigRef.current.brain.autonomousDrawingEnabled) {
        return { completed: false, doodleLabel: null, canvas: null };
      }
      if (worldEditStore.isEditMode() || st.drawMode || st.isThinking) {
        return { completed: false, doodleLabel: null, canvas: null };
      }
    }

    const controller = new AbortController();
    this.activeController = controller;
    const onExtAbort = () => controller.abort();
    options?.externalSignal?.addEventListener('abort', onExtAbort, { once: true });

    const easelBridge = worldStore.canvases.easel;
    const floorBridge = worldStore.canvases.floor;
    const easelHidden = worldEditStore.getBuiltInTransform('easel').hidden;

    const easelHasInk = Boolean(easelBridge?.hasInk?.());
    const easelLastUserDrawAt = easelBridge?.getLastUserDrawAt?.() ?? 0;
    const floorLastUserDrawAt = floorBridge?.getLastUserDrawAt?.() ?? 0;
    // Always allow Yumi to cleanly clear her OWN old easel sketch (when user hasn't drawn on the easel)
    // so consecutive easel drawings never overlap into a tangled pile!
    const canClearOldCanvas =
      miConfigRef.current.brain.allowMiClearOldSketches ||
      (easelHasInk && easelLastUserDrawAt === 0);

    const placement = resolveAutoSketchPlacement({
      preferredCanvas: options?.preferredCanvas,
      easelHidden,
      easelHasInk,
      floorHasInk: Boolean(floorBridge?.hasInk?.()),
      easelLastUserDrawAt,
      floorLastUserDrawAt,
      allowMiClearOldSketches: canClearOldCanvas,
      quadrantCursor: this.quadrantCursor,
      nowMs: Date.now(),
    });
    this.quadrantCursor = placement.nextQuadrantCursor;

    const canvas = placement.canvas;
    const bridge = worldStore.canvases[canvas];
    if (!bridge) {
      options?.externalSignal?.removeEventListener('abort', onExtAbort);
      return { completed: false, doodleLabel: null, canvas: null };
    }

    const grudge = miEmotionState.getGrudgeScore();
    const cortexSnap = miBuiltInCortex.getSnapshot();
    const dominantTrait = Object.entries(cortexSnap.moeWeights).sort(
      (a, b) => b[1] - a[1],
    )[0]?.[0];
    const doodle = selectAutonomousDoodle({
      grudgeScore: grudge,
      affection: (cortexSnap.moodDelta?.valence ?? 0) * 0.5 + 0.5,
      timeOfDay: st.settings.timeOfDay,
      weather: st.settings.weather,
      dominantTrait,
      recentDoodleIds: this.recentDoodleIds,
    });

    // When sketching on the meadow ground, allocate a fresh clear patch anywhere in the 30m meadow
    // (or right near `options.preferNear` when the user tapped "Draw Here")!
    let targetPatchSlotIndex: number | null = null;
    let moveDestX = 0;
    let moveDestZ = 0;
    let moveLookAt: [number, number, number] | null = null;

    if (canvas === 'floor') {
      const obstacles = collectLiveSketchObstacles(st.props);
      const liveClearingRadius = carouselLiveRef.enabled
        ? CAROUSEL_WALKABLE_RADIUS
        : miConfigRef.current.world.clearingRadius;
      const allocated = groundPatchPoolStore.spawnFreshMeadowPatch({
        clearingRadius: liveClearingRadius,
        obstacles,
        owner: 'mi',
        preferNear: options?.preferNear ?? null,
        label: doodle.shortName,
        forceFresh: true,
      });
      targetPatchSlotIndex = allocated.slot.slotIndex;
      const stand = computeGroundPatchStandPoint(
        allocated.slot,
        worldStore.anim.position[0],
        worldStore.anim.position[2],
      );
      moveDestX = stand.standX;
      moveDestZ = stand.standZ;
      moveLookAt = stand.lookAt;
    } else {
      const moveTarget = resolveMoveTarget(canvas, undefined, undefined, st.props);
      moveDestX = moveTarget.dest.x;
      moveDestZ = moveTarget.dest.z;
      moveLookAt = moveTarget.lookAt ?? null;
    }

    this.sketching = true;
    const surfaceName = canvas === 'easel' ? 'easel' : 'meadow';
    worldStore.anim.autonomousActivityLabel =
      canvas === 'easel' ? 'Walking to the easel' : 'Finding a fresh spot to sketch';
    worldStore.anim.autonomousActivityCategory = 'Drawing';

    try {
      // Phase 1: Walk cleanly to the live easel front or fresh meadow sketch patch edge
      worldStore.anim.isSitting = false;
      worldStore.anim.isSittingOnGround = false;
      worldStore.anim.isNapping = false;
      worldStore.anim.targetPosition = [moveDestX, 0, moveDestZ];
      worldStore.anim.isMoving = true;
      if (moveLookAt) {
        worldStore.anim.lookTarget = moveLookAt;
      }

      // Wait until arrived (up to 24s so Mi can walk across the full 30m Vast Meadow)
      const walkStart = Date.now();
      let arrived = false;
      while (!controller.signal.aborted && Date.now() - walkStart < 24_000) {
        const dx = moveDestX - worldStore.anim.position[0];
        const dz = moveDestZ - worldStore.anim.position[2];
        if (Math.hypot(dx, dz) < 0.62) {
          arrived = true;
          break;
        }
        const ok = await sleepAbortable(110, controller.signal);
        if (!ok) return { completed: false, doodleLabel: null, canvas };
      }
      if (controller.signal.aborted || !arrived) {
        worldStore.anim.isMoving = false;
        return { completed: false, doodleLabel: null, canvas };
      }

      // Ensure our allocated meadow slot stays active when sketching begins
      if (canvas === 'floor' && targetPatchSlotIndex !== null) {
        groundPatchPoolStore.focusSlot(targetPatchSlotIndex);
      }

      // Phase 2: Begin real-time progressive sketching!
      worldStore.anim.isMoving = false;
      worldStore.anim.isDrawing = true;
      worldStore.anim.drawingCanvas = canvas;
      worldStore.anim.soloActionPose = 'sketching';
      worldStore.anim.heldProp = 'brush';
      worldStore.equipHeldProp('brush', 'companion');
      worldStore.anim.autonomousActivityLabel =
        canvas === 'easel' ? 'Sketching on the easel' : 'Sketching on the meadow';
      worldStore.anim.autonomousActivityCategory = 'Drawing';

      // Sync focused / grumpy expression while sketching
      const drawExpr =
        grudge > 0.4 ? 'pouty_cheeks' : Math.random() < 0.5 ? 'pondering_hmm' : 'curious_headtilt';
      worldStore.triggerTimedReaction(drawExpr, 5500, 'none', 'hands_chin_think');

      // On fresh meadow patches, use the full clean center of the patch so each spot has a crisp illustration!
      const sketchRegion: SketchRegion =
        canvas === 'floor' ? { x0: 0.14, y0: 0.14, size: 0.72 } : placement.region;
      const strokes = buildDoodleStrokesInRegion(
        doodle.id,
        sketchRegion,
        this.seedCounter++,
      );

      // Always clear the freshly allocated floor patch slot so zero prior strokes can ever bleed in!
      bridge.beginAutoSketch?.(canvas === 'floor' ? true : placement.clearFirst);

      // Distribute strokes smoothly across ~4.6s–7.6s
      let totalSegments = 0;
      for (const s of strokes) {
        totalSegments += Math.max(1, s.points.length - 1);
      }
      const targetDurationMs = Math.min(7600, Math.max(4600, totalSegments * 58));
      const stepMs = Math.max(24, Math.min(82, Math.round(targetDurationMs / Math.max(1, totalSegments))));
      let scratchCounter = 0;

      for (let sIdx = 0; sIdx < strokes.length; sIdx++) {
        if (controller.signal.aborted) {
          return { completed: false, doodleLabel: null, canvas };
        }
        const stroke = strokes[sIdx];
        const pts = stroke.points;
        if (pts.length < 2) continue;

        for (let i = 0; i < pts.length - 1; i++) {
          if (controller.signal.aborted) {
            return { completed: false, doodleLabel: null, canvas };
          }
          const from = pts[i];
          const to = pts[i + 1];
          bridge.drawAutoStrokeSegment?.(from, to, stroke.color, stroke.width);

          const tipWorld = canvasNormToWorld(canvas, to[0], to[1]);
          worldStore.anim.handDrawWorldPos = tipWorld;
          worldStore.anim.lookTarget = tipWorld;

          scratchCounter += 1;
          if (scratchCounter % 3 === 1) {
            soundEngine.playPenScratch();
          }

          const ok = await sleepAbortable(stepMs, controller.signal);
          if (!ok) return { completed: false, doodleLabel: null, canvas };
        }

        // Tiny natural pen-lift pause between strokes
        const pauseOk = await sleepAbortable(95, controller.signal);
        if (!pauseOk) return { completed: false, doodleLabel: null, canvas };
      }

      bridge.finishAutoSketch?.();
      worldStore.markCanvasDirty(canvas);

      // Phase 3: Step back to admire, save memory, and optionally share a quiet remark
      this.cleanupAnim();
      this.recentDoodleIds = [...this.recentDoodleIds.slice(-6), doodle.id];
      this.lastFinishedAt = Date.now();

      const finishExpr =
        grudge > 0.4
          ? 'pouty_cheeks'
          : Math.random() < 0.55
            ? 'proud_puff'
            : Math.random() < 0.5
              ? 'gentle_smile'
              : 'shy_avert';
      worldStore.triggerTimedReaction(
        finishExpr,
        3600,
        grudge > 0.4 ? 'none' : 'sparkle',
        finishExpr === 'proud_puff' ? 'hands_hips_pout' : 'hands_rest',
      );
      worldStore.anim.autonomousActivityLabel = `Admiring her ${doodle.shortName} sketch`;
      worldStore.anim.autonomousActivityCategory = 'Drawing';

      // Store in both Working Memory ("what did you draw?") and Hopfield Episodic Memory
      miWorkingMemory.setLastAutoDoodle(doodle.label, canvas);
      miGameStateEngine.startSketchPictionary(doodle.shortName, canvas);
      miBuiltInCortex.storeHopfieldMemory(
        `sketched ${doodle.label} on the ${surfaceName}`,
        {
          topic: `drew ${doodle.label}`,
          emotionTag: grudge > 0.4 ? 'pouty' : 'happy',
          landmark: surfaceName,
          snippet: `sketched ${doodle.label} on the ${surfaceName}`,
          rewardValence: grudge > 0.4 ? -0.2 : 0.65,
        },
      );
      miMindStream.pushThought('DECIDE', `Sketched ${doodle.label} on the ${surfaceName}`);
      if (canvas === 'floor') {
        const activePatch = groundPatchPoolStore.getActivePatch();
        miAgencyEngine.notifyAutoFloorSketchCompleted(
          activePatch ? [activePatch.x, activePatch.z] : [0.35, 1.35],
        );
      }

      const allowRemark =
        options?.forced ||
        (miConfigRef.current.brain.unpromptedWhispersEnabled && Math.random() < 0.62);
      if (allowRemark && worldStore.canAcceptSpeech(options?.forced ? 'user' : 'ambient')) {
        const pool =
          grudge > 0.4
            ? FINISH_REMARKS_GRUMPY
            : finishExpr === 'shy_avert'
              ? FINISH_REMARKS_SHY
              : FINISH_REMARKS_WARM;
        const tpl = pickFreshFromPool(pool);
        const line = tpl.replace('{doodle}', doodle.label).replace('{canvas}', surfaceName);
        worldStore.typeSpeech(line, grudge > 0.4 ? 'annoyed' : 'curious', {
          autoHideMs: 4400,
          priority: options?.forced ? 'user' : 'ambient',
          expressionHint: finishExpr,
        });
      }

      // Brief admire pause
      await sleepAbortable(2200, controller.signal);
      return { completed: true, doodleLabel: doodle.label, canvas };
    } finally {
      options?.externalSignal?.removeEventListener('abort', onExtAbort);
      if (this.activeController === controller) {
        this.activeController = null;
      }
      this.sketching = false;
      this.cleanupAnim();
      worldStore.anim.autonomousActivityLabel = null;
      worldStore.anim.autonomousActivityCategory = null;
    }
  }

  /**
   * Immediately triggers Mi to walk to the easel (or a fresh meadow ground patch)
   * and sketch a doodle right now.
   */
  public triggerMiDrawNow(
    preferredCanvas?: CanvasTarget,
    preferNear?: readonly [number, number] | null,
  ): void {
    worldStore.setActiveDrawer('none');
    worldStore.setDrawMode(false);
    worldStore.interruptCurrentAction();
    void this.runAutoSketch({ preferredCanvas, forced: true, preferNear });
  }
}

export const miAutoSketcher = new MiAutoSketcher();
