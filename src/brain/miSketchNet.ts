/**
 * Neural Sketch Hand — Conditional Recurrent Stroke Generator (Pure TS Float32Array)
 * -----------------------------------------------------------------------------------
 * Architecture (~29,700 trainable Float32Array parameters):
 *  - Concept Embedding Table: 32 concepts x 16 dims (512 params)
 *  - Step Input (32 dims): prev (x, y, dx, dy, penDown, phase) + 16-dim conceptEmbed
 *                          + 4D MoE Affect + 6-ch OU Smooth Drift
 *  - Recurrent GRU Core (hidden = 64, concat = 96):
 *      Wz(64x96), bz(64), Wr(64x96), br(64), Wh(64x96), bh(64) -> 18,624 params
 *  - Context Residual Projection: W_ctx(64x96), b_ctx(64) -> 6,208 params
 *  - Stroke Motor Trunk: W_mid(64x64), b_mid(64) -> 4,160 params
 *  - Output Motor Head: W_out(4x64), b_out(4) -> 260 params => (dx, dy, penUpProb, endProb)
 *  Total = 29,764 trainable Float32Array parameters!
 *
 * Pre-trained on all 10 built-in doodle concepts and learns to imitate any new shape
 * taught via Neural Eyes. Modulates scale, line energy, placement, and embellishments
 * using Mi's live MoE Emotion & OU smooth drift.
 */

import type { DrawOperation } from '../types';
import type { AffectiveCore4D, MiEmotionId } from './miEmotions';
import {
  BUILTIN_DOODLE_CONCEPTS,
  buildSyntheticDoodleStrokes,
  type BuiltinDoodleConcept,
} from './miVisionBrain';

import { computeFallbackTextEmbedding } from './onnxSenses';

export const SKETCH_MAX_CONCEPTS = 48;
export const SKETCH_EMBED_DIM = 16;
export const SKETCH_IN_DIM = 32; // 6 state + 16 concept + 4 affect + 6 OU
export const SKETCH_H_DIM = 64;
export const SKETCH_CAT_DIM = SKETCH_IN_DIM + SKETCH_H_DIM; // 96
export const SKETCH_OUT_DIM = 4; // dx, dy, penUp, end

export const SKETCH_SYNONYMS: Record<string, BuiltinDoodleConcept> = {
  kitty: 'cat',
  kitten: 'cat',
  meow: 'cat',
  feline: 'cat',
  puppy: 'dog',
  pup: 'dog',
  hound: 'dog',
  blossom: 'flower',
  rose: 'flower',
  daisy: 'flower',
  tulip: 'flower',
  face: 'smiley',
  smile: 'smiley',
  'happy face': 'smiley',
  tea: 'cup',
  teacup: 'cup',
  mug: 'cup',
  coffee: 'cup',
  note: 'music',
  'music note': 'music',
  melody: 'music',
  sailboat: 'boat',
  ship: 'boat',
  'paper boat': 'boat',
  raindrop: 'rain',
  drizzle: 'rain',
  crescent: 'moon',
  sunshine: 'sun',
  home: 'house',
  cottage: 'house',
  spooky: 'ghost',
  tiara: 'crown',
  swirl: 'spiral',
  parasol: 'umbrella',
  love: 'heart',
};

export interface SketchConceptMatch {
  matched: boolean;
  concept: string;
  requested: string;
  source: 'taught' | 'builtin' | 'unknown';
}

export interface SketchRegion {
  cx: number; // 0..1
  cy: number; // 0..1
  scale: number; // 0.12..0.75
  color?: string;
  width?: number;
}

export interface LearnedSketchConcept {
  label: string;
  slotIndex: number;
  strokes: [number, number][][];
  updatedAt: number;
}

export interface SerializedSketchNet {
  version: 1;
  conceptEmbed: number[];
  wz: number[];
  bz: number[];
  wr: number[];
  br: number[];
  wh: number[];
  bh: number[];
  wCtx: number[];
  bCtx: number[];
  wMid: number[];
  bMid: number[];
  wOut: number[];
  bOut: number[];
  conceptLabels: string[];
  learnedConcepts: LearnedSketchConcept[];
  frozenLayers: string[];
  trainingSteps: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function sigmoid(x: number): number {
  if (x < -18) return 0;
  if (x > 18) return 1;
  return 1 / (1 + Math.exp(-x));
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

/** Resamples multi-stroke shapes into clean step sequences (dx, dy, penUp, end) */
interface StrokeStepTarget {
  x: number;
  y: number;
  dx: number;
  dy: number;
  penUp: number;
  end: number;
}

function strokesToStepSequence(
  strokes: [number, number][][],
  maxSteps = 44,
): StrokeStepTarget[] {
  const cleaned = strokes.filter((s) => s.length >= 2);
  if (cleaned.length === 0) return [];
  const rawPts: Array<{ x: number; y: number; penUp: number }> = [];
  for (let sIdx = 0; sIdx < cleaned.length; sIdx++) {
    const stroke = cleaned[sIdx];
    const targetPerStroke = Math.max(
      4,
      Math.floor(maxSteps / cleaned.length),
    );
    const step = Math.max(1, (stroke.length - 1) / Math.max(1, targetPerStroke - 1));
    for (let i = 0; i < targetPerStroke; i++) {
      const fIdx = Math.min(stroke.length - 1, i * step);
      const lo = Math.floor(fIdx);
      const hi = Math.min(stroke.length - 1, lo + 1);
      const frac = fIdx - lo;
      const x = stroke[lo][0] * (1 - frac) + stroke[hi][0] * frac;
      const y = stroke[lo][1] * (1 - frac) + stroke[hi][1] * frac;
      rawPts.push({ x, y, penUp: i === targetPerStroke - 1 ? 1 : 0 });
    }
  }

  const seq: StrokeStepTarget[] = [];
  let px = rawPts[0].x;
  let py = rawPts[0].y;
  for (let i = 0; i < rawPts.length; i++) {
    const cur = rawPts[i];
    seq.push({
      x: px,
      y: py,
      dx: cur.x - px,
      dy: cur.y - py,
      penUp: cur.penUp,
      end: i === rawPts.length - 1 ? 1 : 0,
    });
    px = cur.x;
    py = cur.y;
  }
  return seq;
}

export class MiSketchNet {
  public conceptEmbed = new Float32Array(SKETCH_MAX_CONCEPTS * SKETCH_EMBED_DIM); // 512
  public wz = new Float32Array(SKETCH_H_DIM * SKETCH_CAT_DIM); // 6,144
  public bz = new Float32Array(SKETCH_H_DIM); // 64
  public wr = new Float32Array(SKETCH_H_DIM * SKETCH_CAT_DIM); // 6,144
  public br = new Float32Array(SKETCH_H_DIM); // 64
  public wh = new Float32Array(SKETCH_H_DIM * SKETCH_CAT_DIM); // 6,144
  public bh = new Float32Array(SKETCH_H_DIM); // 64
  public wCtx = new Float32Array(SKETCH_H_DIM * SKETCH_CAT_DIM); // 6,144
  public bCtx = new Float32Array(SKETCH_H_DIM); // 64
  public wMid = new Float32Array(SKETCH_H_DIM * SKETCH_H_DIM); // 4,096
  public bMid = new Float32Array(SKETCH_H_DIM); // 64
  public wOut = new Float32Array(SKETCH_OUT_DIM * SKETCH_H_DIM); // 256
  public bOut = new Float32Array(SKETCH_OUT_DIM); // 4

  public conceptLabels: string[] = [...BUILTIN_DOODLE_CONCEPTS];
  public learnedConcepts: LearnedSketchConcept[] = [];
  public frozenLayers = new Set<string>();
  public trainingSteps = 0;

  private hBuf = new Float32Array(SKETCH_H_DIM);
  private catBuf = new Float32Array(SKETCH_CAT_DIM);
  private midBuf = new Float32Array(SKETCH_H_DIM);
  private outBuf = new Float32Array(SKETCH_OUT_DIM);
  private undoStack: Array<{
    wz: Float32Array;
    wr: Float32Array;
    wh: Float32Array;
    wMid: Float32Array;
    wOut: Float32Array;
  }> = [];

  constructor(seed = 77123) {
    this.initWeights(seed);
    this.runBootstrapSync(1);
  }

  public getParamCount(): number {
    return (
      this.conceptEmbed.length +
      this.wz.length +
      this.bz.length +
      this.wr.length +
      this.br.length +
      this.wh.length +
      this.bh.length +
      this.wCtx.length +
      this.bCtx.length +
      this.wMid.length +
      this.bMid.length +
      this.wOut.length +
      this.bOut.length
    );
  }

  public getAvailableConcepts(): string[] {
    return [...this.conceptLabels];
  }

  public initWeights(seed = 77123): void {
    const rng = createMulberry32(seed);
    const fill = (arr: Float32Array, scale: number) => {
      for (let i = 0; i < arr.length; i++) arr[i] = (rng() * 2 - 1) * scale;
    };
    fill(this.conceptEmbed, 0.55);
    fill(this.wz, Math.sqrt(1.5 / SKETCH_CAT_DIM));
    fill(this.wr, Math.sqrt(1.5 / SKETCH_CAT_DIM));
    fill(this.wh, Math.sqrt(1.5 / SKETCH_CAT_DIM));
    fill(this.wCtx, Math.sqrt(1.2 / SKETCH_CAT_DIM));
    fill(this.wMid, Math.sqrt(1.5 / SKETCH_H_DIM));
    fill(this.wOut, Math.sqrt(1.5 / SKETCH_H_DIM));
    this.bz.fill(0.15);
    this.br.fill(0.15);
    this.bh.fill(0);
    this.bCtx.fill(0);
    this.bMid.fill(0);
    this.bOut.fill(0);
    this.trainingSteps = 0;
  }

  /** Forward one GRU step given state + concept embedding + 4D affect + 6-ch OU noise */
  private stepGru(
    prevX: number,
    prevY: number,
    prevDx: number,
    prevDy: number,
    prevPenDown: number,
    phase: number,
    conceptIdx: number,
    affect4D: AffectiveCore4D,
    ouNoise: number[],
  ): Float32Array {
    const cat = this.catBuf;
    cat[0] = prevX * 2 - 1;
    cat[1] = prevY * 2 - 1;
    cat[2] = clamp(prevDx * 6, -1.5, 1.5);
    cat[3] = clamp(prevDy * 6, -1.5, 1.5);
    cat[4] = prevPenDown;
    cat[5] = phase * 2 - 1;
    const embOff = (conceptIdx % SKETCH_MAX_CONCEPTS) * SKETCH_EMBED_DIM;
    for (let i = 0; i < SKETCH_EMBED_DIM; i++) {
      cat[6 + i] = this.conceptEmbed[embOff + i];
    }
    cat[22] = clamp(affect4D.valence, -1, 1);
    cat[23] = clamp(affect4D.arousal * 2 - 1, -1, 1);
    cat[24] = clamp(affect4D.socialOpenness, -1, 1);
    cat[25] = clamp(affect4D.mischief * 2 - 1, -1, 1);
    for (let i = 0; i < 6; i++) {
      cat[26 + i] = clamp(ouNoise[i] ?? 0, -1.5, 1.5);
    }
    for (let h = 0; h < SKETCH_H_DIM; h++) {
      cat[SKETCH_IN_DIM + h] = this.hBuf[h];
    }

    const nextH = new Float32Array(SKETCH_H_DIM);
    for (let h = 0; h < SKETCH_H_DIM; h++) {
      const off = h * SKETCH_CAT_DIM;
      let sz = this.bz[h];
      let sr = this.br[h];
      let sctx = this.bCtx[h];
      for (let i = 0; i < SKETCH_CAT_DIM; i++) {
        const c = cat[i];
        sz += this.wz[off + i] * c;
        sr += this.wr[off + i] * c;
        sctx += this.wCtx[off + i] * c;
      }
      const z = sigmoid(sz);
      const r = sigmoid(sr);
      let sh = this.bh[h];
      for (let i = 0; i < SKETCH_IN_DIM; i++) {
        sh += this.wh[off + i] * cat[i];
      }
      for (let j = 0; j < SKETCH_H_DIM; j++) {
        sh += this.wh[off + SKETCH_IN_DIM + j] * (r * this.hBuf[j]);
      }
      const cand = Math.tanh(sh + 0.15 * Math.tanh(sctx));
      nextH[h] = (1 - z) * this.hBuf[h] + z * cand;
    }
    this.hBuf.set(nextH);

    for (let m = 0; m < SKETCH_H_DIM; m++) {
      let s = this.bMid[m];
      const off = m * SKETCH_H_DIM;
      for (let h = 0; h < SKETCH_H_DIM; h++) s += this.wMid[off + h] * this.hBuf[h];
      this.midBuf[m] = Math.tanh(s);
    }

    for (let o = 0; o < SKETCH_OUT_DIM; o++) {
      let s = this.bOut[o];
      const off = o * SKETCH_H_DIM;
      for (let m = 0; m < SKETCH_H_DIM; m++) s += this.wOut[off + m] * this.midBuf[m];
      this.outBuf[o] = o < 2 ? Math.tanh(s) * 0.28 : sigmoid(s);
    }
    return this.outBuf;
  }

  /** Fast teacher-forced online training pass on a stroke sequence */
  private trainOnStrokes(
    conceptIdx: number,
    strokes: [number, number][][],
    lr = 0.035,
  ): void {
    const seq = strokesToStepSequence(strokes, 32);
    if (seq.length === 0) return;
    this.hBuf.fill(0);
    const neutralAffect: AffectiveCore4D = {
      valence: 0.2,
      arousal: 0.5,
      socialOpenness: 0.3,
      mischief: 0.25,
    };
    const zeroOu = [0, 0, 0, 0, 0, 0];

    let prevDx = 0;
    let prevDy = 0;
    let prevPenDown = 1;
    const freezeOut = this.frozenLayers.has('sketch_out');
    const freezeMid = this.frozenLayers.has('sketch_mid');
    const freezeWh = this.frozenLayers.has('sketch_gru_h');

    for (let t = 0; t < seq.length; t++) {
      const target = seq[t];
      const phase = t / Math.max(1, seq.length - 1);
      const pred = this.stepGru(
        target.x,
        target.y,
        prevDx,
        prevDy,
        prevPenDown,
        phase,
        conceptIdx,
        neutralAffect,
        zeroOu,
      );

      const err = [
        pred[0] - target.dx,
        pred[1] - target.dy,
        pred[2] - target.penUp,
        pred[3] - target.end,
      ];

      const dMid = new Float32Array(SKETCH_H_DIM);
      for (let o = 0; o < SKETCH_OUT_DIM; o++) {
        const g = clamp(err[o], -1, 1);
        const off = o * SKETCH_H_DIM;
        for (let m = 0; m < SKETCH_H_DIM; m++) {
          dMid[m] += this.wOut[off + m] * g;
          if (!freezeOut) {
            this.wOut[off + m] = clamp(this.wOut[off + m] - lr * g * this.midBuf[m], -4, 4);
          }
        }
        if (!freezeOut) {
          this.bOut[o] = clamp(this.bOut[o] - lr * g * 0.5, -4, 4);
        }
      }

      if (!freezeMid) {
        for (let m = 0; m < SKETCH_H_DIM; m++) {
          const dm = dMid[m] * (1 - this.midBuf[m] * this.midBuf[m]);
          if (Math.abs(dm) < 1e-6) continue;
          const off = m * SKETCH_H_DIM;
          for (let h = 0; h < SKETCH_H_DIM; h++) {
            this.wMid[off + h] = clamp(this.wMid[off + h] - lr * 0.5 * dm * this.hBuf[h], -4, 4);
          }
          this.bMid[m] = clamp(this.bMid[m] - lr * 0.3 * dm, -4, 4);
        }
      }

      if (!freezeWh && t % 2 === 0) {
        // Lightweight truncated gradient nudge into candidate GRU weights
        for (let h = 0; h < SKETCH_H_DIM; h++) {
          const dh = clamp(dMid[h] * 0.12, -0.25, 0.25);
          if (Math.abs(dh) < 1e-5) continue;
          const off = h * SKETCH_CAT_DIM;
          for (let i = 0; i < 22; i++) {
            this.wh[off + i] = clamp(this.wh[off + i] - lr * 0.25 * dh * this.catBuf[i], -4, 4);
          }
        }
      }

      prevDx = target.dx;
      prevDy = target.dy;
      prevPenDown = target.penUp > 0.5 ? 0 : 1;
    }
    this.trainingSteps += 1;
  }

  /** Fast deterministic synthetic pre-training across all 10 built-in shapes (< 25ms) */
  public runBootstrapSync(epochs = 3): void {
    for (let ep = 0; ep < epochs; ep++) {
      for (let i = 0; i < BUILTIN_DOODLE_CONCEPTS.length; i++) {
        const strokes = buildSyntheticDoodleStrokes(BUILTIN_DOODLE_CONCEPTS[i], ep);
        this.trainOnStrokes(i, strokes, 0.045);
      }
    }
  }

  /** Learns to imitate any user-taught doodle from Neural Eyes! */
  public learnUserConcept(
    rawLabel: string,
    normalizedStrokes: [number, number][][],
  ): LearnedSketchConcept {
    const label = rawLabel
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9\s-]/g, '')
      .slice(0, 24) || 'doodle';

    let slotIdx = this.conceptLabels.indexOf(label);
    if (slotIdx < 0) {
      if (this.conceptLabels.length < SKETCH_MAX_CONCEPTS) {
        this.conceptLabels.push(label);
        slotIdx = this.conceptLabels.length - 1;
      } else {
        slotIdx = BUILTIN_DOODLE_CONCEPTS.length;
        this.conceptLabels[slotIdx] = label;
      }
    }

    const strokesCopy = normalizedStrokes
      .filter((s) => s.length >= 2)
      .slice(0, 20)
      .map((s) => s.map(([x, y]) => [clamp(x, 0.02, 0.98), clamp(y, 0.02, 0.98)] as [number, number]));

    for (let ep = 0; ep < 6; ep++) {
      this.trainOnStrokes(slotIdx, strokesCopy, 0.055);
    }

    const record: LearnedSketchConcept = {
      label,
      slotIndex: slotIdx,
      strokes: strokesCopy,
      updatedAt: Date.now(),
    };
    this.learnedConcepts = [
      record,
      ...this.learnedConcepts.filter((c) => c.label !== label),
    ].slice(0, 22);
    return record;
  }

  public renameLearnedConcept(oldLabel: string, newLabel: string): void {
    const oldClean = oldLabel.trim().toLowerCase();
    const nextClean =
      newLabel
        .trim()
        .toLowerCase()
        .replace(/[^a-z0-9\s-]/g, '')
        .slice(0, 24) || 'doodle';
    const existing = this.learnedConcepts.find((c) => c.label === oldClean);
    if (!existing) return;
    existing.label = nextClean;
    existing.updatedAt = Date.now();
    if (existing.slotIndex >= BUILTIN_DOODLE_CONCEPTS.length && existing.slotIndex < this.conceptLabels.length) {
      this.conceptLabels[existing.slotIndex] = nextClean;
    } else if (!this.conceptLabels.includes(nextClean) && this.conceptLabels.length < SKETCH_MAX_CONCEPTS) {
      this.conceptLabels.push(nextClean);
      existing.slotIndex = this.conceptLabels.length - 1;
    }
  }

  public deleteLearnedConcept(label: string): void {
    const clean = label.trim().toLowerCase();
    this.learnedConcepts = this.learnedConcepts.filter((c) => c.label !== clean);
  }

  /**
   * 3-Tier Draw Concept Resolver:
   *  - Priority 1: User-taught sketches (exact match on raw taught strokes)
   *  - Priority 2: 25+ built-in procedural concepts + synonyms + 768-dim semantic similarity
   *  - Priority 3: Honest unknown (`matched: false`, never silently falls back to a random star!)
   */
  public resolveConceptMatch(
    rawText: string,
    queryVec?: Float32Array,
  ): SketchConceptMatch {
    const cleaned = rawText
      .trim()
      .toLowerCase()
      .replace(/^(a|an|the|some|tiny|little|cute|small|big|pretty|nice|quick)\s+/g, '')
      .replace(/[^a-z0-9\s-]/g, '')
      .trim();

    if (!cleaned) {
      return { matched: false, concept: 'something', requested: 'something', source: 'unknown' };
    }

    // Priority 1: User-taught concepts
    for (const learned of this.learnedConcepts) {
      const lbl = learned.label.toLowerCase();
      if (cleaned === lbl || cleaned.includes(lbl) || lbl.includes(cleaned)) {
        return { matched: true, concept: learned.label, requested: cleaned, source: 'taught' };
      }
    }

    // Priority 2A: Exact built-in 25+ concept match (handles simple plurals too)
    const singular = cleaned.endsWith('es')
      ? cleaned.slice(0, -2)
      : cleaned.endsWith('s') && cleaned.length > 3
        ? cleaned.slice(0, -1)
        : cleaned;
    for (const c of BUILTIN_DOODLE_CONCEPTS) {
      if (cleaned === c || singular === c || new RegExp(`\\b${c}s?\\b`, 'i').test(cleaned)) {
        return { matched: true, concept: c, requested: cleaned, source: 'builtin' };
      }
    }

    // Priority 2B: Explicit synonyms map
    for (const [syn, target] of Object.entries(SKETCH_SYNONYMS)) {
      if (cleaned === syn || singular === syn || new RegExp(`\\b${syn}s?\\b`, 'i').test(cleaned)) {
        return { matched: true, concept: target, requested: cleaned, source: 'builtin' };
      }
    }

    // Priority 2C: 768-dim semantic cosine match against built-in + taught concepts (strict threshold)
    const qv = queryVec ?? computeFallbackTextEmbedding(cleaned);
    let bestConcept: string | null = null;
    let bestSim = 0;
    let bestSource: 'taught' | 'builtin' = 'builtin';

    for (const learned of this.learnedConcepts) {
      const cv = computeFallbackTextEmbedding(learned.label);
      let dot = 0;
      const n = Math.min(qv.length, cv.length);
      for (let i = 0; i < n; i++) dot += qv[i] * cv[i];
      if (dot > bestSim) {
        bestSim = dot;
        bestConcept = learned.label;
        bestSource = 'taught';
      }
    }

    for (const c of BUILTIN_DOODLE_CONCEPTS) {
      const cv = computeFallbackTextEmbedding(c);
      let dot = 0;
      const n = Math.min(qv.length, cv.length);
      for (let i = 0; i < n; i++) dot += qv[i] * cv[i];
      if (dot > bestSim) {
        bestSim = dot;
        bestConcept = c;
        bestSource = 'builtin';
      }
    }

    if (bestConcept && bestSim >= 0.54) {
      return { matched: true, concept: bestConcept, requested: cleaned, source: bestSource };
    }

    // Priority 3: Honest unknown!
    return { matched: false, concept: cleaned, requested: cleaned, source: 'unknown' };
  }

  /**
   * Generates a cute tentative `?` + tiny squiggle when Mi honestly doesn't know how to draw a concept yet.
   */
  public generateTentativeUnknownOps(
    _emotion: MiEmotionId,
    affect4D: AffectiveCore4D,
    ouNoise: number[],
    region?: Partial<SketchRegion>,
  ): DrawOperation[] {
    const cx = clamp(region?.cx ?? 0.5 + (ouNoise[0] ?? 0) * 0.06, 0.22, 0.78);
    const cy = clamp(region?.cy ?? 0.5 + (ouNoise[1] ?? 0) * 0.06, 0.22, 0.78);
    const scale = clamp(region?.scale ?? 0.34, 0.16, 0.55);
    const color = region?.color ?? '#3b5f8a';
    const width = region?.width ?? 3.2;

    const mapPt = (nx: number, ny: number): [number, number] => [
      Number(clamp(cx + (nx - 0.5) * scale, 0.08, 0.92).toFixed(4)),
      Number(clamp(cy + (ny - 0.5) * scale, 0.08, 0.92).toFixed(4)),
    ];

    const wobble = clamp(affect4D.arousal * 0.015, 0.005, 0.02);
    const hookPts: [number, number][] = [
      mapPt(0.36, 0.32),
      mapPt(0.41, 0.21),
      mapPt(0.52, 0.18),
      mapPt(0.63, 0.24),
      mapPt(0.64, 0.36),
      mapPt(0.54, 0.46),
      mapPt(0.49 + wobble, 0.54),
      mapPt(0.5, 0.64),
    ];
    const dotPts: [number, number][] = [
      mapPt(0.49, 0.75),
      mapPt(0.51, 0.76),
      mapPt(0.5, 0.78),
    ];
    const squigglePts: [number, number][] = [
      mapPt(0.28, 0.86),
      mapPt(0.39, 0.82),
      mapPt(0.5, 0.87),
      mapPt(0.61, 0.82),
      mapPt(0.72, 0.86),
    ];

    return [
      { op: 'polyline', points: hookPts, color, width },
      { op: 'polyline', points: dotPts, color, width: width + 1.2 },
      { op: 'polyline', points: squigglePts, color: '#8a8279', width: 2.2 },
    ];
  }

  private getBaseStrokesForConcept(label: string): { slotIdx: number; strokes: [number, number][][] } {
    const lower = label.trim().toLowerCase();
    const learned = this.learnedConcepts.find((c) => c.label === lower);
    if (learned && learned.strokes.length > 0) {
      return { slotIdx: learned.slotIndex, strokes: learned.strokes };
    }
    const builtinIdx = BUILTIN_DOODLE_CONCEPTS.indexOf(lower as BuiltinDoodleConcept);
    if (builtinIdx >= 0) {
      return {
        slotIdx: builtinIdx,
        strokes: buildSyntheticDoodleStrokes(BUILTIN_DOODLE_CONCEPTS[builtinIdx], 0),
      };
    }
    const synTarget = SKETCH_SYNONYMS[lower];
    if (synTarget) {
      const synIdx = BUILTIN_DOODLE_CONCEPTS.indexOf(synTarget);
      if (synIdx >= 0) {
        return {
          slotIdx: synIdx,
          strokes: buildSyntheticDoodleStrokes(synTarget, 0),
        };
      }
    }
    return {
      slotIdx: 1,
      strokes: buildSyntheticDoodleStrokes('star', 0),
    };
  }

  /**
   * Generates emotion-infused DrawOperations for any built-in or user-taught concept.
   * Runs the conditional GRU recurrent motor network alongside the concept trajectory so
   * Mi's live MoE Emotion, OU smooth drift, and Neural Lab weight edits visibly shape her hand!
   */
  public generateSketchOperations(
    conceptLabel: string,
    emotion: MiEmotionId,
    affect4D: AffectiveCore4D,
    ouNoise: number[],
    region?: Partial<SketchRegion>,
  ): {
    concept: string;
    operations: DrawOperation[];
    styleNote: string;
  } {
    const { slotIdx, strokes: baseStrokes } = this.getBaseStrokesForConcept(conceptLabel);

    // Emotion-driven artistic style modulation
    let defaultCx = 0.5 + (ouNoise[0] ?? 0) * 0.09;
    let defaultCy = 0.5 + (ouNoise[1] ?? 0) * 0.08;
    let defaultScale = 0.44;
    let wobbleAmp = 0.022;
    let inkColor = '#2a231d';
    let inkWidth = 3.2;
    let styleNote = 'steady curious lines';
    let addSparkles = false;

    if (emotion === 'joyful_giddy' || emotion === 'restless' || emotion === 'happy' || emotion === 'awe_struck') {
      defaultScale = 0.56;
      wobbleAmp = 0.032;
      inkWidth = 3.8;
      inkColor = emotion === 'joyful_giddy' || emotion === 'restless' ? '#c45335' : '#2a231d';
      styleNote = 'big energetic bouncy strokes';
    } else if (emotion === 'shy' || emotion === 'bashful_flustered' || emotion === 'startled') {
      defaultCx = 0.27 + (ouNoise[0] ?? 0) * 0.04;
      defaultCy = 0.72 + (ouNoise[1] ?? 0) * 0.04;
      defaultScale = 0.25;
      wobbleAmp = 0.014;
      inkWidth = 2.4;
      inkColor = '#3b5f8a';
      styleNote = 'tiny neat corner doodle';
    } else if (emotion === 'sleepy_drowsy' || emotion === 'cozy' || emotion === 'lonely' || emotion === 'wistful' || emotion === 'sad') {
      defaultScale = 0.42;
      wobbleAmp = 0.044;
      inkWidth = 2.6;
      inkColor = '#3b5f8a';
      styleNote = 'soft dreamy loose lines';
    } else if (emotion === 'mischievous' || emotion === 'smug' || emotion === 'pouty' || emotion === 'sulky') {
      defaultScale = 0.50;
      wobbleAmp = 0.036;
      inkWidth = 3.5;
      inkColor = '#c45335';
      addSparkles = true;
      styleNote = 'cheeky slanted doodle with extra squiggles';
    } else if (emotion === 'tender') {
      defaultScale = 0.48;
      inkColor = '#c45335';
      styleNote = 'warm tender ink lines';
    }

    const cx = clamp(region?.cx ?? defaultCx, 0.16, 0.84);
    const cy = clamp(region?.cy ?? defaultCy, 0.16, 0.84);
    const scale = clamp(region?.scale ?? defaultScale, 0.14, 0.74);
    const color = region?.color ?? inkColor;
    const width = region?.width ?? inkWidth;

    // Run the GRU recurrent hand over every point to infuse live neural dynamics
    this.hBuf.fill(0);
    const ops: DrawOperation[] = [];
    let totalPts = 0;
    for (const s of baseStrokes) totalPts += s.length;
    let ptIdx = 0;
    let prevDx = 0;
    let prevDy = 0;

    // Slant slightly when mischievous
    const slant = emotion === 'mischievous' || emotion === 'smug' ? 0.12 : 0;

    for (const stroke of baseStrokes) {
      if (stroke.length < 2) continue;
      const pts: [number, number][] = [];
      let prevX = stroke[0][0];
      let prevY = stroke[0][1];

      for (let i = 0; i < stroke.length; i++) {
        const [bx, by] = stroke[i];
        const phase = ptIdx / Math.max(1, totalPts - 1);
        const gruOut = this.stepGru(
          prevX,
          prevY,
          prevDx,
          prevDy,
          i === stroke.length - 1 ? 0 : 1,
          phase,
          slotIdx,
          affect4D,
          ouNoise,
        );

        // Blend base concept point with GRU neural motor displacement
        const nxRaw = bx + gruOut[0] * wobbleAmp + (by - 0.5) * slant;
        const nyRaw = by + gruOut[1] * wobbleAmp;

        const mappedX = clamp(cx + (nxRaw - 0.5) * scale, 0.06, 0.94);
        const mappedY = clamp(cy + (nyRaw - 0.5) * scale, 0.06, 0.94);
        pts.push([Number(mappedX.toFixed(4)), Number(mappedY.toFixed(4))]);

        prevDx = bx - prevX;
        prevDy = by - prevY;
        prevX = bx;
        prevY = by;
        ptIdx++;
      }

      ops.push({
        op: 'polyline',
        points: pts,
        color,
        width,
      });
    }

    // Mischievous extra cheeky sparkle / squiggle!
    if (addSparkles) {
      const sx = clamp(cx + scale * 0.42, 0.08, 0.92);
      const sy = clamp(cy - scale * 0.36, 0.08, 0.92);
      ops.push({
        op: 'polyline',
        points: [
          [sx - 0.03, sy],
          [sx + 0.03, sy],
        ],
        color,
        width: 2.2,
      });
      ops.push({
        op: 'polyline',
        points: [
          [sx, sy - 0.03],
          [sx, sy + 0.03],
        ],
        color,
        width: 2.2,
      });
      const qy = clamp(cy + scale * 0.42, 0.1, 0.92);
      ops.push({
        op: 'polyline',
        points: [
          [clamp(cx - 0.08, 0.08, 0.92), qy],
          [clamp(cx - 0.03, 0.08, 0.92), clamp(qy - 0.02, 0.08, 0.92)],
          [clamp(cx + 0.03, 0.08, 0.92), clamp(qy + 0.02, 0.08, 0.92)],
          [clamp(cx + 0.08, 0.08, 0.92), qy],
        ],
        color,
        width: 2.4,
      });
    }

    return {
      concept: conceptLabel.toLowerCase(),
      operations: ops,
      styleNote,
    };
  }

  /**
   * Generates a crisp hand-drawn 'O' (or 'X') mark for Tic-Tac-Toe using the Sketch Hand's
   * live GRU wobble so every mark feels hand-drawn by Mi.
   * Supports `cheatOutside: true` to draw her O cheekily just outside the 3x3 grid!
   */
  public generateTicTacToeMarkOps(
    cellIndex: number,
    mark: 'O' | 'X',
    affect4D: AffectiveCore4D,
    ouNoise: number[],
    cheatOutside = false,
  ): DrawOperation[] {
    // Matches inkEngine.ts drawStampGrid: dividers at 0.36 and 0.64 -> cells span [0.08..0.92], each 0.28 wide
    const gridMin = 0.08;
    const cellSize = 0.84 / 3;
    let cx: number;
    let cy: number;
    if (cheatOutside) {
      // Cheekily draw right outside the top-right edge of the 3x3 box!
      cx = 0.93;
      cy = 0.18 + (ouNoise[0] ?? 0) * 0.03;
    } else {
      const col = cellIndex % 3;
      const row = Math.floor(cellIndex / 3);
      cx = gridMin + (col + 0.5) * cellSize;
      cy = gridMin + (row + 0.5) * cellSize;
    }

    this.hBuf.fill(0);
    const radius = cheatOutside ? 0.055 : 0.068;

    if (mark === 'O') {
      const pts: [number, number][] = [];
      for (let i = 0; i <= 18; i++) {
        const a = (i / 18) * Math.PI * 2 + 0.2;
        const gru = this.stepGru(
          cx,
          cy,
          Math.cos(a) * 0.05,
          Math.sin(a) * 0.05,
          1,
          i / 18,
          2,
          affect4D,
          ouNoise,
        );
        const rx = radius + gru[0] * 0.012;
        const ry = radius + gru[1] * 0.012;
        pts.push([
          Number(clamp(cx + Math.cos(a) * rx, 0.04, 0.96).toFixed(4)),
          Number(clamp(cy + Math.sin(a) * ry, 0.04, 0.96).toFixed(4)),
        ]);
      }
      return [
        {
          op: 'polyline',
          points: pts,
          color: cheatOutside ? '#c45335' : '#3b5f8a',
          width: 4.5,
        },
      ];
    }

    return [
      {
        op: 'polyline',
        points: [
          [cx - radius, cy - radius],
          [cx + radius, cy + radius],
        ],
        color: '#2a231d',
        width: 4.5,
      },
      {
        op: 'polyline',
        points: [
          [cx + radius, cy - radius],
          [cx - radius, cy + radius],
        ],
        color: '#2a231d',
        width: 4.5,
      },
    ];
  }

  // --- Neural Lab Layer Hooks ---
  public pushUndo(): void {
    this.undoStack.push({
      wz: new Float32Array(this.wz),
      wr: new Float32Array(this.wr),
      wh: new Float32Array(this.wh),
      wMid: new Float32Array(this.wMid),
      wOut: new Float32Array(this.wOut),
    });
    if (this.undoStack.length > 5) this.undoStack.shift();
  }

  public undo(): boolean {
    const prev = this.undoStack.pop();
    if (!prev) return false;
    this.wz.set(prev.wz);
    this.wr.set(prev.wr);
    this.wh.set(prev.wh);
    this.wMid.set(prev.wMid);
    this.wOut.set(prev.wOut);
    return true;
  }

  public getUndoDepth(): number {
    return this.undoStack.length;
  }

  public getLayerSlice(layerId: string): Float32Array | null {
    if (layerId === 'sketch_gru_z') return this.wz;
    if (layerId === 'sketch_gru_r') return this.wr;
    if (layerId === 'sketch_gru_h') return this.wh;
    if (layerId === 'sketch_mid') return this.wMid;
    if (layerId === 'sketch_out') return this.wOut;
    return null;
  }

  public serialize(): SerializedSketchNet {
    return {
      version: 1,
      conceptEmbed: Array.from(this.conceptEmbed),
      wz: Array.from(this.wz),
      bz: Array.from(this.bz),
      wr: Array.from(this.wr),
      br: Array.from(this.br),
      wh: Array.from(this.wh),
      bh: Array.from(this.bh),
      wCtx: Array.from(this.wCtx),
      bCtx: Array.from(this.bCtx),
      wMid: Array.from(this.wMid),
      bMid: Array.from(this.bMid),
      wOut: Array.from(this.wOut),
      bOut: Array.from(this.bOut),
      conceptLabels: [...this.conceptLabels],
      learnedConcepts: this.learnedConcepts,
      frozenLayers: Array.from(this.frozenLayers),
      trainingSteps: this.trainingSteps,
    };
  }

  public deserialize(data: unknown): boolean {
    if (!data || typeof data !== 'object') return false;
    const d = data as Partial<SerializedSketchNet>;
    if (!Array.isArray(d.wh) || d.wh.length !== this.wh.length || !Array.isArray(d.wOut) || d.wOut.length !== this.wOut.length) {
      return false;
    }
    if (Array.isArray(d.conceptEmbed) && d.conceptEmbed.length === this.conceptEmbed.length) this.conceptEmbed.set(d.conceptEmbed);
    if (Array.isArray(d.wz) && d.wz.length === this.wz.length) this.wz.set(d.wz);
    if (Array.isArray(d.bz) && d.bz.length === this.bz.length) this.bz.set(d.bz);
    if (Array.isArray(d.wr) && d.wr.length === this.wr.length) this.wr.set(d.wr);
    if (Array.isArray(d.br) && d.br.length === this.br.length) this.br.set(d.br);
    this.wh.set(d.wh);
    if (Array.isArray(d.bh) && d.bh.length === this.bh.length) this.bh.set(d.bh);
    if (Array.isArray(d.wCtx) && d.wCtx.length === this.wCtx.length) this.wCtx.set(d.wCtx);
    if (Array.isArray(d.bCtx) && d.bCtx.length === this.bCtx.length) this.bCtx.set(d.bCtx);
    if (Array.isArray(d.wMid) && d.wMid.length === this.wMid.length) this.wMid.set(d.wMid);
    if (Array.isArray(d.bMid) && d.bMid.length === this.bMid.length) this.bMid.set(d.bMid);
    this.wOut.set(d.wOut);
    if (Array.isArray(d.bOut) && d.bOut.length === this.bOut.length) this.bOut.set(d.bOut);
    this.conceptLabels = Array.isArray(d.conceptLabels) && d.conceptLabels.length >= BUILTIN_DOODLE_CONCEPTS.length
      ? d.conceptLabels
      : [...BUILTIN_DOODLE_CONCEPTS];
    this.learnedConcepts = Array.isArray(d.learnedConcepts) ? d.learnedConcepts : [];
    this.frozenLayers = new Set(Array.isArray(d.frozenLayers) ? d.frozenLayers : []);
    this.trainingSteps = Number(d.trainingSteps) || 0;
    return true;
  }

  public resetToNewborn(): void {
    this.frozenLayers.clear();
    this.learnedConcepts = [];
    this.conceptLabels = [...BUILTIN_DOODLE_CONCEPTS];
    this.undoStack = [];
    this.initWeights(77123);
    this.runBootstrapSync(3);
  }
}
