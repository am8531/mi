/**
 * Flagship Mobile Brain Edition — 4-Tier ~9.2M+ Custom Trainable Neural Architecture
 * ----------------------------------------------------------------------------------
 * Pure TypeScript Float32Array networks with SiLU, LayerNorm, Sparse Top-2 MoE gating,
 * AdamW + Hebbian online learning, zero per-frame GC allocations, and binary IndexedDB
 * persistence (~37 MB Float32Array blobs in `mi_world_brain_db`, NEVER localStorage).
 *
 *  Tier A  — 60 FPS Motor & Micro-Expression MoE (`MiMotorMicroMoE`, ~235K + `MiNeuralBrain` ~42K = ~277K / ~280K):
 *            64 -> 128 + Sparse Top-2 4-Expert Residual MoE (128 -> 216 -> 128) + Rig(17) & Expr(7) heads (<0.3ms/frame).
 *  Tier B1 — Dense Semantic "Ears" MoE (`MiSemanticEarsMoE`, ~3.62M):
 *            1088 (1024-dim Ears + 64-dim Context) -> 512 + Sparse Top-2 6-Expert Residual MoE (512 -> 448 -> 512)
 *            + Intent(31), Tone(32), Concept-Binding(256), Valence(16), Memory-Key(256) heads.
 *  Tier B2 — Dense Visual & 3D World-Cognitive MoE (`MiWorldCognitiveMoE`, ~4.33M, async ~2 Hz):
 *            1152 (768-dim CLIP + 256-dim Ears state + 96-dim Egocentric 3D World + 32-dim Drives) -> 512
 *            + Sparse Top-2 8-Expert Residual MoE (512 -> 448 -> 512)
 *            + Object Curiosity(32), Emotion Transition(18), Action(24), Salience(36) heads.
 *  Tier B3 — Associative Episodic & Social Memory Network (`MiEpisodicMemoryNet`, ~1.09M):
 *            512 -> 1024 -> 512 LN+SiLU Residual Associative Net + Preference/Affinity(48) + Recall Gate(32).
 */

import { EARS_EMBED_DIM, EYES_EMBED_DIM } from './onnxSenses';

// Tier A — 60 FPS Micro-Motor & Expression MoE
export const MOTOR_MICRO_IN_DIM = 64;
export const MOTOR_MICRO_H_DIM = 128;
export const MOTOR_MICRO_EXP_H = 216;
export const MOTOR_MICRO_EXPERTS = 4;
export const MOTOR_MICRO_RIG_DIM = 17;
export const MOTOR_MICRO_EXPR_DIM = 7;

// Tier B1 — Dense Semantic "Ears" MoE (~3.62M)
export const SEMANTIC_CTX_DIM = 64;
export const SEMANTIC_IN_DIM = EARS_EMBED_DIM + SEMANTIC_CTX_DIM; // 1088
export const SEMANTIC_H_DIM = 512;
export const SEMANTIC_EXP_H = 448;
export const SEMANTIC_EXPERTS = 6;
export const SEMANTIC_INTENT_DIM = 31;
export const SEMANTIC_TONE_DIM = 32;
export const SEMANTIC_CONCEPT_DIM = 256;
export const SEMANTIC_VALENCE_DIM = 16;
export const SEMANTIC_MEMKEY_DIM = 256;

// Tier B2 — Dense Visual & 3D World-Cognitive MoE (~4.33M)
export const WORLD_STATE_DIM = 96;
export const WORLD_DRIVES_DIM = 32;
export const WORLD_SEMANTIC_SLICE = 256;
export const WORLD_COG_IN_DIM =
  EYES_EMBED_DIM + WORLD_SEMANTIC_SLICE + WORLD_STATE_DIM + WORLD_DRIVES_DIM; // 1152
export const WORLD_COG_H_DIM = 512;
export const WORLD_COG_EXP_H = 448;
export const WORLD_COG_EXPERTS = 8;
export const WORLD_COG_ATTN_DIM = 32;
export const WORLD_COG_EMO_DIM = 18;
export const WORLD_COG_ACT_DIM = 24;
export const WORLD_COG_REL_DIM = 36;

// Tier B3 — Associative Episodic & Social Memory Network (~1.09M)
export const EPISODIC_IN_DIM = 512;
export const EPISODIC_H_DIM = 1024;
export const EPISODIC_OUT_DIM = 512;
export const EPISODIC_PREF_DIM = 48;
export const EPISODIC_GATE_DIM = 32;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function silu(x: number): number {
  if (x >= 16) return x;
  if (x <= -16) return 0;
  return x / (1 + Math.exp(-x));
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

function fillXavier(arr: Float32Array, fanIn: number, fanOut: number, rng: () => number): void {
  const limit = Math.sqrt(2 / (fanIn + fanOut));
  for (let i = 0; i < arr.length; i++) {
    arr[i] = (rng() * 2 - 1) * limit;
  }
}

function layerNormInPlace(
  x: Float32Array,
  gamma: Float32Array,
  beta: Float32Array,
  out: Float32Array,
): void {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let variance = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mean;
    variance += d * d;
  }
  const invStd = 1 / Math.sqrt(variance / n + 1e-5);
  for (let i = 0; i < n; i++) {
    out[i] = (x[i] - mean) * invStd * gamma[i] + beta[i];
  }
}

function softmax(logits: Float32Array, out: Float32Array): void {
  let maxV = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxV) maxV = logits[i];
  }
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(clamp(logits[i] - maxV, -20, 20));
    out[i] = e;
    sum += e;
  }
  const inv = sum > 1e-12 ? 1 / sum : 1 / logits.length;
  for (let i = 0; i < logits.length; i++) out[i] *= inv;
}

function selectTop2(probs: Float32Array): [number, number] {
  let top1 = 0;
  let top2 = probs.length > 1 ? 1 : 0;
  if (probs.length > 1 && probs[1] > probs[0]) {
    top1 = 1;
    top2 = 0;
  }
  for (let e = 2; e < probs.length; e++) {
    if (probs[e] > probs[top1]) {
      top2 = top1;
      top1 = e;
    } else if (probs[e] > probs[top2]) {
      top2 = e;
    }
  }
  return [top1, top2];
}

// ============================================================================
// Forward Result Types
// ============================================================================

export interface MotorMicroForwardResult {
  hidden128: Float32Array;
  gateProbs: Float32Array; // 4
  activeExperts: [number, number];
  rigDelta17: Float32Array; // subtle bounded [-1..1] motor refinements
  exprDelta7: Float32Array; // subtle bounded [-1..1] micro-expression refinements
  latencyMs: number;
}

export interface SemanticEarsForwardResult {
  hidden512: Float32Array;
  state256: Float32Array;
  memoryKey256: Float32Array;
  gateProbs: Float32Array; // 6
  activeExperts: [number, number];
  intentProbs: Float32Array; // 31
  toneProbs: Float32Array; // 32
  conceptLogits: Float32Array; // 256
  valenceHead: Float32Array; // 16
  latencyMs: number;
}

export interface WorldCognitiveForwardResult {
  hidden512: Float32Array;
  /** Backwards-compatible alias referencing the first 384 dims of hidden512 */
  hidden384: Float32Array;
  gateProbs: Float32Array; // 8
  activeExperts: [number, number];
  objectCuriosity: Float32Array; // 32
  emotionShifts: Float32Array; // 18
  actionProbs: Float32Array; // 24
  relevanceScores: Float32Array; // 36
  latencyMs: number;
}

export interface EpisodicMemoryForwardResult {
  memoryState512: Float32Array;
  preferences48: Float32Array; // [-1..1] affinity vector
  recallGates32: Float32Array; // [0..1] salience recall gates
  affinityScore: number; // scalar summary [-1..1]
  latencyMs: number;
}

// ============================================================================
// Tier A: 60 FPS Motor & Micro-Expression Sparse Top-2 MoE (~235K params)
// Paired with MiNeuralBrain (~42K) => ~277K (~280K) Tier A Motor total!
// ============================================================================
export class MiMotorMicroMoE {
  public wIn = new Float32Array(MOTOR_MICRO_H_DIM * MOTOR_MICRO_IN_DIM);
  public bIn = new Float32Array(MOTOR_MICRO_H_DIM);
  public ln1G = new Float32Array(MOTOR_MICRO_H_DIM);
  public ln1B = new Float32Array(MOTOR_MICRO_H_DIM);

  public wGate = new Float32Array(MOTOR_MICRO_EXPERTS * MOTOR_MICRO_H_DIM);
  public bGate = new Float32Array(MOTOR_MICRO_EXPERTS);

  public expW1: Float32Array[] = [];
  public expB1: Float32Array[] = [];
  public expW2: Float32Array[] = [];
  public expB2: Float32Array[] = [];

  public ln2G = new Float32Array(MOTOR_MICRO_H_DIM);
  public ln2B = new Float32Array(MOTOR_MICRO_H_DIM);

  public wRig = new Float32Array(MOTOR_MICRO_RIG_DIM * MOTOR_MICRO_H_DIM);
  public bRig = new Float32Array(MOTOR_MICRO_RIG_DIM);
  public wExpr = new Float32Array(MOTOR_MICRO_EXPR_DIM * MOTOR_MICRO_H_DIM);
  public bExpr = new Float32Array(MOTOR_MICRO_EXPR_DIM);

  public frozenLayers = new Set<string>();
  public trainSteps = 0;
  public lastLoss = 0.25;
  public lastActiveExperts: [number, number] = [0, 1];
  public lastForwardMs = 0.12;

  // Zero-GC scratch buffers
  private inBuf = new Float32Array(MOTOR_MICRO_IN_DIM);
  private projBuf = new Float32Array(MOTOR_MICRO_H_DIM);
  private ln1Buf = new Float32Array(MOTOR_MICRO_H_DIM);
  private gateLogits = new Float32Array(MOTOR_MICRO_EXPERTS);
  private gateProbs = new Float32Array(MOTOR_MICRO_EXPERTS);
  private expMidBuf = new Float32Array(MOTOR_MICRO_EXP_H);
  private moeSumBuf = new Float32Array(MOTOR_MICRO_H_DIM);
  private hiddenOut = new Float32Array(MOTOR_MICRO_H_DIM);
  private rigOut = new Float32Array(MOTOR_MICRO_RIG_DIM);
  private exprOut = new Float32Array(MOTOR_MICRO_EXPR_DIM);

  constructor(seed = 280001) {
    for (let e = 0; e < MOTOR_MICRO_EXPERTS; e++) {
      this.expW1.push(new Float32Array(MOTOR_MICRO_EXP_H * MOTOR_MICRO_H_DIM));
      this.expB1.push(new Float32Array(MOTOR_MICRO_EXP_H));
      this.expW2.push(new Float32Array(MOTOR_MICRO_H_DIM * MOTOR_MICRO_EXP_H));
      this.expB2.push(new Float32Array(MOTOR_MICRO_H_DIM));
    }
    this.initWeights(seed);
  }

  public getParamCount(): number {
    let total =
      this.wIn.length +
      this.bIn.length +
      this.ln1G.length +
      this.ln1B.length +
      this.wGate.length +
      this.bGate.length +
      this.ln2G.length +
      this.ln2B.length +
      this.wRig.length +
      this.bRig.length +
      this.wExpr.length +
      this.bExpr.length;
    for (let e = 0; e < MOTOR_MICRO_EXPERTS; e++) {
      total +=
        this.expW1[e].length +
        this.expB1[e].length +
        this.expW2[e].length +
        this.expB2[e].length;
    }
    return total;
  }

  public initWeights(seed = 280001): void {
    const rng = createMulberry32(seed);
    fillXavier(this.wIn, MOTOR_MICRO_IN_DIM, MOTOR_MICRO_H_DIM, rng);
    this.bIn.fill(0);
    this.ln1G.fill(1);
    this.ln1B.fill(0);
    fillXavier(this.wGate, MOTOR_MICRO_H_DIM, MOTOR_MICRO_EXPERTS, rng);
    this.bGate.fill(0);
    for (let e = 0; e < MOTOR_MICRO_EXPERTS; e++) {
      fillXavier(this.expW1[e], MOTOR_MICRO_H_DIM, MOTOR_MICRO_EXP_H, rng);
      this.expB1[e].fill(0);
      fillXavier(this.expW2[e], MOTOR_MICRO_EXP_H, MOTOR_MICRO_H_DIM, rng);
      for (let i = 0; i < this.expW2[e].length; i++) this.expW2[e][i] *= 0.25;
      this.expB2[e].fill(0);
    }
    this.ln2G.fill(1);
    this.ln2B.fill(0);
    // Keep micro-refinement heads subtle at init so Mi's default resting poise stays pure
    fillXavier(this.wRig, MOTOR_MICRO_H_DIM, MOTOR_MICRO_RIG_DIM, rng);
    for (let i = 0; i < this.wRig.length; i++) this.wRig[i] *= 0.25;
    this.bRig.fill(0);
    fillXavier(this.wExpr, MOTOR_MICRO_H_DIM, MOTOR_MICRO_EXPR_DIM, rng);
    for (let i = 0; i < this.wExpr.length; i++) this.wExpr[i] *= 0.2;
    this.bExpr.fill(0);
    this.trainSteps = 0;
    this.lastLoss = 0.25;
  }

  public resetToNewborn(): void {
    this.frozenLayers.clear();
    this.initWeights(280001);
  }

  public forward(motorIn64: Float32Array): MotorMicroForwardResult {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.inBuf.fill(0);
    const nIn = Math.min(MOTOR_MICRO_IN_DIM, motorIn64.length);
    for (let i = 0; i < nIn; i++) this.inBuf[i] = motorIn64[i];

    // 1. Dense 64 -> 128 + LayerNorm + SiLU
    for (let h = 0; h < MOTOR_MICRO_H_DIM; h++) {
      let s = this.bIn[h];
      const off = h * MOTOR_MICRO_IN_DIM;
      for (let i = 0; i < MOTOR_MICRO_IN_DIM; i++) {
        s += this.wIn[off + i] * this.inBuf[i];
      }
      this.projBuf[h] = s;
    }
    layerNormInPlace(this.projBuf, this.ln1G, this.ln1B, this.ln1Buf);
    for (let h = 0; h < MOTOR_MICRO_H_DIM; h++) {
      this.ln1Buf[h] = silu(this.ln1Buf[h]);
    }

    // 2. Sparse Top-2 Gate over 4 Motor Experts
    for (let e = 0; e < MOTOR_MICRO_EXPERTS; e++) {
      let s = this.bGate[e];
      const off = e * MOTOR_MICRO_H_DIM;
      for (let h = 0; h < MOTOR_MICRO_H_DIM; h++) s += this.wGate[off + h] * this.ln1Buf[h];
      this.gateLogits[e] = s;
    }
    softmax(this.gateLogits, this.gateProbs);
    const activePair = selectTop2(this.gateProbs);
    this.lastActiveExperts = activePair;

    const topSum = Math.max(1e-6, this.gateProbs[activePair[0]] + this.gateProbs[activePair[1]]);
    const w0 = this.gateProbs[activePair[0]] / topSum;
    const w1 = this.gateProbs[activePair[1]] / topSum;

    // 3. Evaluate ONLY Top-2 Experts (<0.2ms)
    this.moeSumBuf.set(this.ln1Buf);
    for (let k = 0; k < 2; k++) {
      const e = activePair[k];
      const gw = k === 0 ? w0 : w1;
      const ew1 = this.expW1[e];
      const eb1 = this.expB1[e];
      for (let m = 0; m < MOTOR_MICRO_EXP_H; m++) {
        let s = eb1[m];
        const off = m * MOTOR_MICRO_H_DIM;
        for (let h = 0; h < MOTOR_MICRO_H_DIM; h++) s += ew1[off + h] * this.ln1Buf[h];
        this.expMidBuf[m] = silu(s);
      }
      const ew2 = this.expW2[e];
      const eb2 = this.expB2[e];
      for (let h = 0; h < MOTOR_MICRO_H_DIM; h++) {
        let s = eb2[h];
        const off = h * MOTOR_MICRO_EXP_H;
        for (let m = 0; m < MOTOR_MICRO_EXP_H; m++) s += ew2[off + m] * this.expMidBuf[m];
        this.moeSumBuf[h] += gw * s;
      }
    }

    // 4. Post-MoE LN + Micro-Refinement Heads
    layerNormInPlace(this.moeSumBuf, this.ln2G, this.ln2B, this.hiddenOut);

    for (let r = 0; r < MOTOR_MICRO_RIG_DIM; r++) {
      let s = this.bRig[r];
      const off = r * MOTOR_MICRO_H_DIM;
      for (let h = 0; h < MOTOR_MICRO_H_DIM; h++) s += this.wRig[off + h] * this.hiddenOut[h];
      this.rigOut[r] = Math.tanh(s);
    }
    for (let ex = 0; ex < MOTOR_MICRO_EXPR_DIM; ex++) {
      let s = this.bExpr[ex];
      const off = ex * MOTOR_MICRO_H_DIM;
      for (let h = 0; h < MOTOR_MICRO_H_DIM; h++) s += this.wExpr[off + h] * this.hiddenOut[h];
      this.exprOut[ex] = Math.tanh(s);
    }

    const elapsed = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
    this.lastForwardMs = Number(Math.max(0.05, elapsed).toFixed(3));

    return {
      hidden128: this.hiddenOut,
      gateProbs: this.gateProbs,
      activeExperts: activePair,
      rigDelta17: this.rigOut,
      exprDelta7: this.exprOut,
      latencyMs: this.lastForwardMs,
    };
  }

  public reinforceOnline(reward: number, lr = 0.008): void {
    const r = clamp(reward, -1, 1);
    const topE = this.lastActiveExperts[0];
    if (!this.frozenLayers.has(`motor_micro_exp${topE}_w2`)) {
      const w2 = this.expW2[topE];
      const step = lr * r * 0.05;
      for (let h = 0; h < MOTOR_MICRO_H_DIM; h += 2) {
        const post = this.hiddenOut[h];
        const off = h * MOTOR_MICRO_EXP_H;
        for (let m = 0; m < MOTOR_MICRO_EXP_H; m += 4) {
          w2[off + m] = clamp(w2[off + m] + step * post * this.expMidBuf[m], -2.5, 2.5);
        }
      }
    }
    this.trainSteps += 1;
    this.lastLoss = Number((this.lastLoss * 0.85 + Math.abs(1 - r) * 0.15).toFixed(4));
  }

  public getLayerSlice(layerId: string): Float32Array | null {
    switch (layerId) {
      case 'motor_micro_win':
        return this.wIn;
      case 'motor_micro_gate':
        return this.wGate;
      case 'motor_micro_exp0_w1':
        return this.expW1[0];
      case 'motor_micro_exp0_w2':
        return this.expW2[0];
      case 'motor_micro_exp1_w1':
        return this.expW1[1];
      case 'motor_micro_exp1_w2':
        return this.expW2[1];
      case 'motor_micro_rig':
        return this.wRig;
      case 'motor_micro_expr':
        return this.wExpr;
      default:
        return null;
    }
  }

  public exportBinaryWeights(): Record<string, Float32Array> {
    const out: Record<string, Float32Array> = {
      wIn: new Float32Array(this.wIn),
      bIn: new Float32Array(this.bIn),
      ln1G: new Float32Array(this.ln1G),
      ln1B: new Float32Array(this.ln1B),
      wGate: new Float32Array(this.wGate),
      bGate: new Float32Array(this.bGate),
      ln2G: new Float32Array(this.ln2G),
      ln2B: new Float32Array(this.ln2B),
      wRig: new Float32Array(this.wRig),
      bRig: new Float32Array(this.bRig),
      wExpr: new Float32Array(this.wExpr),
      bExpr: new Float32Array(this.bExpr),
    };
    for (let e = 0; e < MOTOR_MICRO_EXPERTS; e++) {
      out[`exp${e}W1`] = new Float32Array(this.expW1[e]);
      out[`exp${e}B1`] = new Float32Array(this.expB1[e]);
      out[`exp${e}W2`] = new Float32Array(this.expW2[e]);
      out[`exp${e}B2`] = new Float32Array(this.expB2[e]);
    }
    return out;
  }

  public importBinaryWeights(
    weights: Record<string, Float32Array>,
    meta?: { trainSteps?: number; lastLoss?: number; frozenLayers?: string[] },
  ): boolean {
    if (!weights.wIn || weights.wIn.length !== this.wIn.length) return false;
    const copyIf = (dst: Float32Array, src?: Float32Array) => {
      if (src && src.length === dst.length) dst.set(src);
    };
    copyIf(this.wIn, weights.wIn);
    copyIf(this.bIn, weights.bIn);
    copyIf(this.ln1G, weights.ln1G);
    copyIf(this.ln1B, weights.ln1B);
    copyIf(this.wGate, weights.wGate);
    copyIf(this.bGate, weights.bGate);
    for (let e = 0; e < MOTOR_MICRO_EXPERTS; e++) {
      copyIf(this.expW1[e], weights[`exp${e}W1`]);
      copyIf(this.expB1[e], weights[`exp${e}B1`]);
      copyIf(this.expW2[e], weights[`exp${e}W2`]);
      copyIf(this.expB2[e], weights[`exp${e}B2`]);
    }
    copyIf(this.ln2G, weights.ln2G);
    copyIf(this.ln2B, weights.ln2B);
    copyIf(this.wRig, weights.wRig);
    copyIf(this.bRig, weights.bRig);
    copyIf(this.wExpr, weights.wExpr);
    copyIf(this.bExpr, weights.bExpr);
    if (meta) {
      this.trainSteps = Number(meta.trainSteps) || 0;
      this.lastLoss = Number(meta.lastLoss) || 0.25;
      this.frozenLayers = new Set(Array.isArray(meta.frozenLayers) ? meta.frozenLayers : []);
    }
    return true;
  }
}

// ============================================================================
// Tier B1: ~3.62M-Parameter Dense Semantic "Ears" Sparse Top-2 MoE
// ============================================================================
export class MiSemanticEarsMoE {
  public wIn = new Float32Array(SEMANTIC_H_DIM * SEMANTIC_IN_DIM); // 557,056
  public bIn = new Float32Array(SEMANTIC_H_DIM); // 512
  public ln1G = new Float32Array(SEMANTIC_H_DIM); // 512
  public ln1B = new Float32Array(SEMANTIC_H_DIM); // 512

  public wGate = new Float32Array(SEMANTIC_EXPERTS * SEMANTIC_H_DIM); // 3,072
  public bGate = new Float32Array(SEMANTIC_EXPERTS); // 6

  public expW1: Float32Array[] = [];
  public expB1: Float32Array[] = [];
  public expW2: Float32Array[] = [];
  public expB2: Float32Array[] = [];

  public ln2G = new Float32Array(SEMANTIC_H_DIM); // 512
  public ln2B = new Float32Array(SEMANTIC_H_DIM); // 512

  public wIntent = new Float32Array(SEMANTIC_INTENT_DIM * SEMANTIC_H_DIM); // 15,872
  public bIntent = new Float32Array(SEMANTIC_INTENT_DIM); // 31
  public wTone = new Float32Array(SEMANTIC_TONE_DIM * SEMANTIC_H_DIM); // 16,384
  public bTone = new Float32Array(SEMANTIC_TONE_DIM); // 32
  public wConcept = new Float32Array(SEMANTIC_CONCEPT_DIM * SEMANTIC_H_DIM); // 131,072
  public bConcept = new Float32Array(SEMANTIC_CONCEPT_DIM); // 256
  public wValence = new Float32Array(SEMANTIC_VALENCE_DIM * SEMANTIC_H_DIM); // 8,192
  public bValence = new Float32Array(SEMANTIC_VALENCE_DIM); // 16
  public wMemKey = new Float32Array(SEMANTIC_MEMKEY_DIM * SEMANTIC_H_DIM); // 131,072
  public bMemKey = new Float32Array(SEMANTIC_MEMKEY_DIM); // 256

  // First-moment AdamW buffers for fast online adaptation
  private mIntent = new Float32Array(SEMANTIC_INTENT_DIM * SEMANTIC_H_DIM);
  private mConcept = new Float32Array(SEMANTIC_CONCEPT_DIM * SEMANTIC_H_DIM);

  public frozenLayers = new Set<string>();
  public trainSteps = 0;
  public lastLoss = 0.65;
  public lastState256 = new Float32Array(WORLD_SEMANTIC_SLICE);
  public lastMemKey256 = new Float32Array(SEMANTIC_MEMKEY_DIM);
  public lastGateProbs = new Float32Array(SEMANTIC_EXPERTS).fill(1 / SEMANTIC_EXPERTS);
  public lastActiveExperts: [number, number] = [0, 1];
  public lastForwardMs = 2.4;

  // Scratch buffers
  private inBuf = new Float32Array(SEMANTIC_IN_DIM);
  private projBuf = new Float32Array(SEMANTIC_H_DIM);
  private ln1Buf = new Float32Array(SEMANTIC_H_DIM);
  private gateLogits = new Float32Array(SEMANTIC_EXPERTS);
  private gateProbs = new Float32Array(SEMANTIC_EXPERTS);
  private expMidBuf = new Float32Array(SEMANTIC_EXP_H);
  private moeSumBuf = new Float32Array(SEMANTIC_H_DIM);
  private hiddenOut = new Float32Array(SEMANTIC_H_DIM);
  private intentLogits = new Float32Array(SEMANTIC_INTENT_DIM);
  private intentProbs = new Float32Array(SEMANTIC_INTENT_DIM);
  private toneLogits = new Float32Array(SEMANTIC_TONE_DIM);
  private toneProbs = new Float32Array(SEMANTIC_TONE_DIM);
  private conceptLogits = new Float32Array(SEMANTIC_CONCEPT_DIM);
  private valenceOut = new Float32Array(SEMANTIC_VALENCE_DIM);
  private memKeyOut = new Float32Array(SEMANTIC_MEMKEY_DIM);

  constructor(seed = 362001) {
    for (let e = 0; e < SEMANTIC_EXPERTS; e++) {
      this.expW1.push(new Float32Array(SEMANTIC_EXP_H * SEMANTIC_H_DIM));
      this.expB1.push(new Float32Array(SEMANTIC_EXP_H));
      this.expW2.push(new Float32Array(SEMANTIC_H_DIM * SEMANTIC_EXP_H));
      this.expB2.push(new Float32Array(SEMANTIC_H_DIM));
    }
    this.initWeights(seed);
  }

  public getParamCount(): number {
    let total =
      this.wIn.length +
      this.bIn.length +
      this.ln1G.length +
      this.ln1B.length +
      this.wGate.length +
      this.bGate.length +
      this.ln2G.length +
      this.ln2B.length +
      this.wIntent.length +
      this.bIntent.length +
      this.wTone.length +
      this.bTone.length +
      this.wConcept.length +
      this.bConcept.length +
      this.wValence.length +
      this.bValence.length +
      this.wMemKey.length +
      this.bMemKey.length;
    for (let e = 0; e < SEMANTIC_EXPERTS; e++) {
      total +=
        this.expW1[e].length +
        this.expB1[e].length +
        this.expW2[e].length +
        this.expB2[e].length;
    }
    return total;
  }

  public initWeights(seed = 362001): void {
    const rng = createMulberry32(seed);
    fillXavier(this.wIn, SEMANTIC_IN_DIM, SEMANTIC_H_DIM, rng);
    this.bIn.fill(0);
    this.ln1G.fill(1);
    this.ln1B.fill(0);

    fillXavier(this.wGate, SEMANTIC_H_DIM, SEMANTIC_EXPERTS, rng);
    this.bGate.fill(0);

    for (let e = 0; e < SEMANTIC_EXPERTS; e++) {
      fillXavier(this.expW1[e], SEMANTIC_H_DIM, SEMANTIC_EXP_H, rng);
      this.expB1[e].fill(0);
      fillXavier(this.expW2[e], SEMANTIC_EXP_H, SEMANTIC_H_DIM, rng);
      for (let i = 0; i < this.expW2[e].length; i++) this.expW2[e][i] *= 0.35;
      this.expB2[e].fill(0);
    }

    this.ln2G.fill(1);
    this.ln2B.fill(0);
    fillXavier(this.wIntent, SEMANTIC_H_DIM, SEMANTIC_INTENT_DIM, rng);
    this.bIntent.fill(0);
    fillXavier(this.wTone, SEMANTIC_H_DIM, SEMANTIC_TONE_DIM, rng);
    this.bTone.fill(0);
    fillXavier(this.wConcept, SEMANTIC_H_DIM, SEMANTIC_CONCEPT_DIM, rng);
    this.bConcept.fill(0);
    fillXavier(this.wValence, SEMANTIC_H_DIM, SEMANTIC_VALENCE_DIM, rng);
    this.bValence.fill(0);
    fillXavier(this.wMemKey, SEMANTIC_H_DIM, SEMANTIC_MEMKEY_DIM, rng);
    this.bMemKey.fill(0);
    this.mIntent.fill(0);
    this.mConcept.fill(0);
    this.trainSteps = 0;
    this.lastLoss = 0.65;
  }

  public resetToNewborn(): void {
    this.frozenLayers.clear();
    this.lastState256.fill(0);
    this.lastMemKey256.fill(0);
    this.initWeights(362001);
  }

  public forward(
    embed1024: Float32Array,
    context64?: Float32Array | number[],
  ): SemanticEarsForwardResult {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.inBuf.fill(0);
    const copyLen = Math.min(EARS_EMBED_DIM, embed1024.length);
    for (let i = 0; i < copyLen; i++) this.inBuf[i] = embed1024[i];
    if (context64) {
      const cLen = Math.min(SEMANTIC_CTX_DIM, context64.length);
      for (let i = 0; i < cLen; i++) this.inBuf[EARS_EMBED_DIM + i] = context64[i];
    }

    // 1. Dense projection 1088 -> 512 + LayerNorm + SiLU
    for (let h = 0; h < SEMANTIC_H_DIM; h++) {
      let s = this.bIn[h];
      const off = h * SEMANTIC_IN_DIM;
      for (let i = 0; i < SEMANTIC_IN_DIM; i++) {
        const v = this.inBuf[i];
        if (v !== 0) s += this.wIn[off + i] * v;
      }
      this.projBuf[h] = s;
    }
    layerNormInPlace(this.projBuf, this.ln1G, this.ln1B, this.ln1Buf);
    for (let h = 0; h < SEMANTIC_H_DIM; h++) {
      this.ln1Buf[h] = silu(this.ln1Buf[h]);
    }

    // 2. Sparse Top-2 Gating Network (512 -> 6) with crisp logit contrast
    for (let e = 0; e < SEMANTIC_EXPERTS; e++) {
      let s = this.bGate[e];
      const off = e * SEMANTIC_H_DIM;
      for (let h = 0; h < SEMANTIC_H_DIM; h++) s += this.wGate[off + h] * this.ln1Buf[h];
      this.gateLogits[e] = s * 2.8;
    }
    softmax(this.gateLogits, this.gateProbs);
    this.lastGateProbs.set(this.gateProbs);
    const activePair = selectTop2(this.gateProbs);
    this.lastActiveExperts = activePair;

    const topSum = Math.max(1e-6, this.gateProbs[activePair[0]] + this.gateProbs[activePair[1]]);
    const topWeights = [
      this.gateProbs[activePair[0]] / topSum,
      this.gateProbs[activePair[1]] / topSum,
    ];

    // 3. Evaluate ONLY Top-2 of 6 Semantic Experts (512 -> 448 -> 512)
    this.moeSumBuf.set(this.ln1Buf);
    for (let k = 0; k < 2; k++) {
      const e = activePair[k];
      const gw = topWeights[k];
      const w1 = this.expW1[e];
      const b1 = this.expB1[e];
      for (let m = 0; m < SEMANTIC_EXP_H; m++) {
        let s = b1[m];
        const off = m * SEMANTIC_H_DIM;
        for (let h = 0; h < SEMANTIC_H_DIM; h++) s += w1[off + h] * this.ln1Buf[h];
        this.expMidBuf[m] = silu(s);
      }
      const w2 = this.expW2[e];
      const b2 = this.expB2[e];
      for (let h = 0; h < SEMANTIC_H_DIM; h++) {
        let s = b2[h];
        const off = h * SEMANTIC_EXP_H;
        for (let m = 0; m < SEMANTIC_EXP_H; m++) s += w2[off + m] * this.expMidBuf[m];
        this.moeSumBuf[h] += gw * s;
      }
    }

    // 4. Post-MoE LayerNorm + smooth working-memory latch
    layerNormInPlace(this.moeSumBuf, this.ln2G, this.ln2B, this.hiddenOut);

    for (let i = 0; i < WORLD_SEMANTIC_SLICE; i++) {
      this.lastState256[i] = this.lastState256[i] * 0.25 + this.hiddenOut[i] * 0.75;
    }

    // 5. Output Heads: Intent(31), Tone(32), Concept(256), Valence(16), Memory-Key(256)
    for (let o = 0; o < SEMANTIC_INTENT_DIM; o++) {
      let s = this.bIntent[o];
      const off = o * SEMANTIC_H_DIM;
      for (let h = 0; h < SEMANTIC_H_DIM; h++) s += this.wIntent[off + h] * this.hiddenOut[h];
      this.intentLogits[o] = s;
    }
    softmax(this.intentLogits, this.intentProbs);

    for (let t = 0; t < SEMANTIC_TONE_DIM; t++) {
      let s = this.bTone[t];
      const off = t * SEMANTIC_H_DIM;
      for (let h = 0; h < SEMANTIC_H_DIM; h++) s += this.wTone[off + h] * this.hiddenOut[h];
      this.toneLogits[t] = s;
    }
    softmax(this.toneLogits, this.toneProbs);

    for (let c = 0; c < SEMANTIC_CONCEPT_DIM; c++) {
      let s = this.bConcept[c];
      const off = c * SEMANTIC_H_DIM;
      for (let h = 0; h < SEMANTIC_H_DIM; h++) s += this.wConcept[off + h] * this.hiddenOut[h];
      this.conceptLogits[c] = s;
    }

    for (let v = 0; v < SEMANTIC_VALENCE_DIM; v++) {
      let s = this.bValence[v];
      const off = v * SEMANTIC_H_DIM;
      for (let h = 0; h < SEMANTIC_H_DIM; h++) s += this.wValence[off + h] * this.hiddenOut[h];
      this.valenceOut[v] = Math.tanh(s);
    }

    for (let mk = 0; mk < SEMANTIC_MEMKEY_DIM; mk++) {
      let s = this.bMemKey[mk];
      const off = mk * SEMANTIC_H_DIM;
      for (let h = 0; h < SEMANTIC_H_DIM; h++) s += this.wMemKey[off + h] * this.hiddenOut[h];
      const v = Math.tanh(s);
      this.memKeyOut[mk] = v;
      this.lastMemKey256[mk] = this.lastMemKey256[mk] * 0.25 + v * 0.75;
    }

    const latencyMs = Math.max(
      0.2,
      Number(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0).toFixed(2)),
    );
    this.lastForwardMs = latencyMs;

    return {
      hidden512: this.hiddenOut,
      state256: this.lastState256,
      memoryKey256: this.memKeyOut,
      gateProbs: this.gateProbs,
      activeExperts: activePair,
      intentProbs: this.intentProbs,
      toneProbs: this.toneProbs,
      conceptLogits: this.conceptLogits,
      valenceHead: this.valenceOut,
      latencyMs,
    };
  }

  public trainOnline(params: {
    embed1024?: Float32Array;
    /** Legacy alias kept for compatibility */
    embed768?: Float32Array;
    context64?: Float32Array | number[];
    context32?: Float32Array | number[];
    targetIntentIdx?: number;
    targetToneIdx?: number;
    targetConceptIdx?: number;
    targetValence?: number;
    lr?: number;
  }): number {
    const lr = params.lr ?? 0.025;
    const wd = 0.0005;
    const beta1 = 0.85;
    const emb = params.embed1024 ?? params.embed768 ?? new Float32Array(EARS_EMBED_DIM);
    const ctx = params.context64 ?? params.context32;
    const res = this.forward(emb, ctx);
    let loss = 0;
    let lossTerms = 0;

    if (
      typeof params.targetIntentIdx === 'number' &&
      params.targetIntentIdx >= 0 &&
      params.targetIntentIdx < SEMANTIC_INTENT_DIM
    ) {
      const tIdx = params.targetIntentIdx;
      loss += -Math.log(Math.max(1e-6, res.intentProbs[tIdx]));
      lossTerms += 1;

      if (!this.frozenLayers.has('dense_ears_intent')) {
        for (let o = 0; o < SEMANTIC_INTENT_DIM; o++) {
          const g = res.intentProbs[o] - (o === tIdx ? 1 : 0);
          const off = o * SEMANTIC_H_DIM;
          for (let h = 0; h < SEMANTIC_H_DIM; h++) {
            const idx = off + h;
            const grad = g * res.hidden512[h];
            this.mIntent[idx] = beta1 * this.mIntent[idx] + (1 - beta1) * grad;
            this.wIntent[idx] = clamp(
              this.wIntent[idx] * (1 - lr * wd) - lr * this.mIntent[idx],
              -4,
              4,
            );
          }
          this.bIntent[o] = clamp(this.bIntent[o] - lr * g * 0.5, -4, 4);
        }
      }
    }

    if (
      typeof params.targetToneIdx === 'number' &&
      params.targetToneIdx >= 0 &&
      params.targetToneIdx < SEMANTIC_TONE_DIM
    ) {
      const tIdx = params.targetToneIdx;
      loss += -Math.log(Math.max(1e-6, res.toneProbs[tIdx]));
      lossTerms += 1;
      if (!this.frozenLayers.has('dense_ears_tone')) {
        for (let t = 0; t < SEMANTIC_TONE_DIM; t++) {
          const g = res.toneProbs[t] - (t === tIdx ? 1 : 0);
          const off = t * SEMANTIC_H_DIM;
          for (let h = 0; h < SEMANTIC_H_DIM; h++) {
            this.wTone[off + h] = clamp(
              this.wTone[off + h] * (1 - lr * wd) - lr * g * res.hidden512[h],
              -4,
              4,
            );
          }
          this.bTone[t] = clamp(this.bTone[t] - lr * g * 0.5, -4, 4);
        }
      }
    }

    if (
      typeof params.targetConceptIdx === 'number' &&
      params.targetConceptIdx >= 0 &&
      params.targetConceptIdx < SEMANTIC_CONCEPT_DIM
    ) {
      const cIdx = params.targetConceptIdx;
      const cProbs = new Float32Array(SEMANTIC_CONCEPT_DIM);
      softmax(res.conceptLogits, cProbs);
      loss += -Math.log(Math.max(1e-6, cProbs[cIdx]));
      lossTerms += 1;

      if (!this.frozenLayers.has('dense_ears_concept')) {
        for (let c = 0; c < SEMANTIC_CONCEPT_DIM; c++) {
          const g = cProbs[c] - (c === cIdx ? 1 : 0);
          if (Math.abs(g) < 0.002) continue;
          const off = c * SEMANTIC_H_DIM;
          for (let h = 0; h < SEMANTIC_H_DIM; h++) {
            const idx = off + h;
            const grad = g * res.hidden512[h];
            this.mConcept[idx] = beta1 * this.mConcept[idx] + (1 - beta1) * grad;
            this.wConcept[idx] = clamp(
              this.wConcept[idx] * (1 - lr * wd) - lr * this.mConcept[idx],
              -4,
              4,
            );
          }
          this.bConcept[c] = clamp(this.bConcept[c] - lr * g * 0.5, -4, 4);
        }
      }
    }

    if (typeof params.targetValence === 'number') {
      const targetV = clamp(params.targetValence, -1, 1);
      const err = res.valenceHead[0] - targetV;
      loss += err * err;
      lossTerms += 1;
      if (!this.frozenLayers.has('dense_ears_valence')) {
        const g = err * (1 - res.valenceHead[0] * res.valenceHead[0]);
        for (let h = 0; h < SEMANTIC_H_DIM; h++) {
          this.wValence[h] = clamp(this.wValence[h] - lr * g * res.hidden512[h], -4, 4);
        }
        this.bValence[0] = clamp(this.bValence[0] - lr * g * 0.5, -4, 4);
      }
    }

    // Hebbian reinforcement on active Top-1 expert W2
    const winE = res.activeExperts[0];
    if (!this.frozenLayers.has(`dense_ears_exp${winE}_w2`)) {
      const hebbLr = lr * 0.014;
      const w2 = this.expW2[winE];
      for (let h = 0; h < SEMANTIC_H_DIM; h += 2) {
        const post = res.hidden512[h];
        const off = h * SEMANTIC_EXP_H;
        for (let m = 0; m < SEMANTIC_EXP_H; m += 4) {
          w2[off + m] = clamp(
            w2[off + m] + hebbLr * (post * this.expMidBuf[m] - w2[off + m] * post * post),
            -3,
            3,
          );
        }
      }
    }

    const avgLoss = lossTerms > 0 ? loss / lossTerms : this.lastLoss;
    this.trainSteps += 1;
    this.lastLoss = Number((this.lastLoss * 0.72 + avgLoss * 0.28).toFixed(4));
    return avgLoss;
  }

  public getLayerSlice(layerId: string): Float32Array | null {
    switch (layerId) {
      case 'dense_ears_win':
        return this.wIn;
      case 'dense_ears_gate':
        return this.wGate;
      case 'dense_ears_exp0_w1':
        return this.expW1[0];
      case 'dense_ears_exp0_w2':
        return this.expW2[0];
      case 'dense_ears_exp1_w1':
        return this.expW1[1];
      case 'dense_ears_exp1_w2':
        return this.expW2[1];
      case 'dense_ears_intent':
        return this.wIntent;
      case 'dense_ears_tone':
        return this.wTone;
      case 'dense_ears_concept':
        return this.wConcept;
      case 'dense_ears_valence':
        return this.wValence;
      case 'dense_ears_memkey':
        return this.wMemKey;
      default:
        return null;
    }
  }

  public exportBinaryWeights(): Record<string, Float32Array> {
    const out: Record<string, Float32Array> = {
      wIn: new Float32Array(this.wIn),
      bIn: new Float32Array(this.bIn),
      ln1G: new Float32Array(this.ln1G),
      ln1B: new Float32Array(this.ln1B),
      wGate: new Float32Array(this.wGate),
      bGate: new Float32Array(this.bGate),
      ln2G: new Float32Array(this.ln2G),
      ln2B: new Float32Array(this.ln2B),
      wIntent: new Float32Array(this.wIntent),
      bIntent: new Float32Array(this.bIntent),
      wTone: new Float32Array(this.wTone),
      bTone: new Float32Array(this.bTone),
      wConcept: new Float32Array(this.wConcept),
      bConcept: new Float32Array(this.bConcept),
      wValence: new Float32Array(this.wValence),
      bValence: new Float32Array(this.bValence),
      wMemKey: new Float32Array(this.wMemKey),
      bMemKey: new Float32Array(this.bMemKey),
    };
    for (let e = 0; e < SEMANTIC_EXPERTS; e++) {
      out[`exp${e}W1`] = new Float32Array(this.expW1[e]);
      out[`exp${e}B1`] = new Float32Array(this.expB1[e]);
      out[`exp${e}W2`] = new Float32Array(this.expW2[e]);
      out[`exp${e}B2`] = new Float32Array(this.expB2[e]);
    }
    return out;
  }

  public importBinaryWeights(
    weights: Record<string, Float32Array>,
    meta?: { trainSteps?: number; lastLoss?: number; frozenLayers?: string[] },
  ): boolean {
    if (!weights.wIn || weights.wIn.length !== this.wIn.length) return false;
    const copyIf = (dst: Float32Array, src?: Float32Array) => {
      if (src && src.length === dst.length) dst.set(src);
    };
    copyIf(this.wIn, weights.wIn);
    copyIf(this.bIn, weights.bIn);
    copyIf(this.ln1G, weights.ln1G);
    copyIf(this.ln1B, weights.ln1B);
    copyIf(this.wGate, weights.wGate);
    copyIf(this.bGate, weights.bGate);
    for (let e = 0; e < SEMANTIC_EXPERTS; e++) {
      copyIf(this.expW1[e], weights[`exp${e}W1`]);
      copyIf(this.expB1[e], weights[`exp${e}B1`]);
      copyIf(this.expW2[e], weights[`exp${e}W2`]);
      copyIf(this.expB2[e], weights[`exp${e}B2`]);
    }
    copyIf(this.ln2G, weights.ln2G);
    copyIf(this.ln2B, weights.ln2B);
    copyIf(this.wIntent, weights.wIntent);
    copyIf(this.bIntent, weights.bIntent);
    copyIf(this.wTone, weights.wTone);
    copyIf(this.bTone, weights.bTone);
    copyIf(this.wConcept, weights.wConcept);
    copyIf(this.bConcept, weights.bConcept);
    copyIf(this.wValence, weights.wValence);
    copyIf(this.bValence, weights.bValence);
    copyIf(this.wMemKey, weights.wMemKey);
    copyIf(this.bMemKey, weights.bMemKey);
    if (meta) {
      this.trainSteps = Number(meta.trainSteps) || 0;
      this.lastLoss = Number(meta.lastLoss) || 0.65;
      this.frozenLayers = new Set(Array.isArray(meta.frozenLayers) ? meta.frozenLayers : []);
    }
    return true;
  }
}

// ============================================================================
// Tier B2: ~4.33M-Parameter Sparse Top-2 Visual & 3D World-Cognitive MoE
// Evaluates ONLY Top-2 of 8 experts asynchronously (~2 Hz, outside useFrame!)
// ============================================================================
export class MiWorldCognitiveMoE {
  public wIn = new Float32Array(WORLD_COG_H_DIM * WORLD_COG_IN_DIM); // 589,824
  public bIn = new Float32Array(WORLD_COG_H_DIM); // 512
  public ln1G = new Float32Array(WORLD_COG_H_DIM); // 512
  public ln1B = new Float32Array(WORLD_COG_H_DIM); // 512

  public wGate = new Float32Array(WORLD_COG_EXPERTS * WORLD_COG_H_DIM); // 4,096
  public bGate = new Float32Array(WORLD_COG_EXPERTS); // 8

  public expW1: Float32Array[] = [];
  public expB1: Float32Array[] = [];
  public expW2: Float32Array[] = [];
  public expB2: Float32Array[] = [];

  public ln2G = new Float32Array(WORLD_COG_H_DIM); // 512
  public ln2B = new Float32Array(WORLD_COG_H_DIM); // 512

  public wAttn = new Float32Array(WORLD_COG_ATTN_DIM * WORLD_COG_H_DIM); // 16,384
  public bAttn = new Float32Array(WORLD_COG_ATTN_DIM); // 32
  public wEmo = new Float32Array(WORLD_COG_EMO_DIM * WORLD_COG_H_DIM); // 9,216
  public bEmo = new Float32Array(WORLD_COG_EMO_DIM); // 18
  public wAct = new Float32Array(WORLD_COG_ACT_DIM * WORLD_COG_H_DIM); // 12,288
  public bAct = new Float32Array(WORLD_COG_ACT_DIM); // 24
  public wRel = new Float32Array(WORLD_COG_REL_DIM * WORLD_COG_H_DIM); // 18,432
  public bRel = new Float32Array(WORLD_COG_REL_DIM); // 36

  public frozenLayers = new Set<string>();
  public trainSteps = 0;
  public lastLoss = 0.58;
  public lastActiveExperts: [number, number] = [0, 1];
  public lastGateProbs = new Float32Array(WORLD_COG_EXPERTS).fill(1 / WORLD_COG_EXPERTS);
  public lastForwardMs = 2.1;
  public lastHidden256 = new Float32Array(256);
  public lastObjectCuriosity = new Float32Array(WORLD_COG_ATTN_DIM);

  // Scratch buffers
  private inBuf = new Float32Array(WORLD_COG_IN_DIM);
  private projBuf = new Float32Array(WORLD_COG_H_DIM);
  private ln1Buf = new Float32Array(WORLD_COG_H_DIM);
  private gateLogits = new Float32Array(WORLD_COG_EXPERTS);
  private gateProbs = new Float32Array(WORLD_COG_EXPERTS);
  private expMidBuf = new Float32Array(WORLD_COG_EXP_H);
  private moeSumBuf = new Float32Array(WORLD_COG_H_DIM);
  private hiddenOut = new Float32Array(WORLD_COG_H_DIM);
  private attnOut = new Float32Array(WORLD_COG_ATTN_DIM);
  private emoOut = new Float32Array(WORLD_COG_EMO_DIM);
  private actLogits = new Float32Array(WORLD_COG_ACT_DIM);
  private actProbs = new Float32Array(WORLD_COG_ACT_DIM);
  private relOut = new Float32Array(WORLD_COG_REL_DIM);

  constructor(seed = 433002) {
    for (let e = 0; e < WORLD_COG_EXPERTS; e++) {
      this.expW1.push(new Float32Array(WORLD_COG_EXP_H * WORLD_COG_H_DIM));
      this.expB1.push(new Float32Array(WORLD_COG_EXP_H));
      this.expW2.push(new Float32Array(WORLD_COG_H_DIM * WORLD_COG_EXP_H));
      this.expB2.push(new Float32Array(WORLD_COG_H_DIM));
    }
    this.initWeights(seed);
  }

  public getParamCount(): number {
    let total =
      this.wIn.length +
      this.bIn.length +
      this.ln1G.length +
      this.ln1B.length +
      this.wGate.length +
      this.bGate.length +
      this.ln2G.length +
      this.ln2B.length +
      this.wAttn.length +
      this.bAttn.length +
      this.wEmo.length +
      this.bEmo.length +
      this.wAct.length +
      this.bAct.length +
      this.wRel.length +
      this.bRel.length;
    for (let e = 0; e < WORLD_COG_EXPERTS; e++) {
      total +=
        this.expW1[e].length +
        this.expB1[e].length +
        this.expW2[e].length +
        this.expB2[e].length;
    }
    return total;
  }

  public initWeights(seed = 433002): void {
    const rng = createMulberry32(seed);
    fillXavier(this.wIn, WORLD_COG_IN_DIM, WORLD_COG_H_DIM, rng);
    this.bIn.fill(0);
    this.ln1G.fill(1);
    this.ln1B.fill(0);

    fillXavier(this.wGate, WORLD_COG_H_DIM, WORLD_COG_EXPERTS, rng);
    this.bGate.fill(0);

    for (let e = 0; e < WORLD_COG_EXPERTS; e++) {
      fillXavier(this.expW1[e], WORLD_COG_H_DIM, WORLD_COG_EXP_H, rng);
      this.expB1[e].fill(0);
      fillXavier(this.expW2[e], WORLD_COG_EXP_H, WORLD_COG_H_DIM, rng);
      for (let i = 0; i < this.expW2[e].length; i++) this.expW2[e][i] *= 0.35;
      this.expB2[e].fill(0);
    }

    this.ln2G.fill(1);
    this.ln2B.fill(0);
    fillXavier(this.wAttn, WORLD_COG_H_DIM, WORLD_COG_ATTN_DIM, rng);
    this.bAttn.fill(0);
    fillXavier(this.wEmo, WORLD_COG_H_DIM, WORLD_COG_EMO_DIM, rng);
    this.bEmo.fill(0);
    fillXavier(this.wAct, WORLD_COG_H_DIM, WORLD_COG_ACT_DIM, rng);
    this.bAct.fill(0);
    fillXavier(this.wRel, WORLD_COG_H_DIM, WORLD_COG_REL_DIM, rng);
    this.bRel.fill(0);
    this.trainSteps = 0;
    this.lastLoss = 0.58;
  }

  public resetToNewborn(): void {
    this.frozenLayers.clear();
    this.lastHidden256.fill(0);
    this.initWeights(433002);
  }

  public forward(
    clip768: Float32Array,
    semantic256: Float32Array,
    world96: Float32Array,
    drives32: Float32Array,
  ): WorldCognitiveForwardResult {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.inBuf.fill(0);
    const nClip = Math.min(EYES_EMBED_DIM, clip768.length);
    for (let i = 0; i < nClip; i++) this.inBuf[i] = clip768[i];
    const nSem = Math.min(WORLD_SEMANTIC_SLICE, semantic256.length);
    for (let i = 0; i < nSem; i++) this.inBuf[EYES_EMBED_DIM + i] = semantic256[i];
    const wOff = EYES_EMBED_DIM + WORLD_SEMANTIC_SLICE;
    const nWorld = Math.min(WORLD_STATE_DIM, world96.length);
    for (let i = 0; i < nWorld; i++) this.inBuf[wOff + i] = world96[i];
    const dOff = wOff + WORLD_STATE_DIM;
    const nDrives = Math.min(WORLD_DRIVES_DIM, drives32.length);
    for (let i = 0; i < nDrives; i++) this.inBuf[dOff + i] = drives32[i];

    // 1. Dense Input Projection 1152 -> 512 + LayerNorm + SiLU
    for (let h = 0; h < WORLD_COG_H_DIM; h++) {
      let s = this.bIn[h];
      const off = h * WORLD_COG_IN_DIM;
      for (let i = 0; i < WORLD_COG_IN_DIM; i++) {
        const v = this.inBuf[i];
        if (v !== 0) s += this.wIn[off + i] * v;
      }
      this.projBuf[h] = s;
    }
    layerNormInPlace(this.projBuf, this.ln1G, this.ln1B, this.ln1Buf);
    for (let h = 0; h < WORLD_COG_H_DIM; h++) {
      this.ln1Buf[h] = silu(this.ln1Buf[h]);
    }

    // 2. Sparse Top-2 Gating over 8 Experts
    for (let e = 0; e < WORLD_COG_EXPERTS; e++) {
      let s = this.bGate[e];
      const off = e * WORLD_COG_H_DIM;
      for (let h = 0; h < WORLD_COG_H_DIM; h++) s += this.wGate[off + h] * this.ln1Buf[h];
      this.gateLogits[e] = s;
    }
    softmax(this.gateLogits, this.gateProbs);
    this.lastGateProbs.set(this.gateProbs);

    const activePair = selectTop2(this.gateProbs);
    this.lastActiveExperts = activePair;
    const topSum = Math.max(
      1e-6,
      this.gateProbs[activePair[0]] + this.gateProbs[activePair[1]],
    );
    const topWeights = [
      this.gateProbs[activePair[0]] / topSum,
      this.gateProbs[activePair[1]] / topSum,
    ];

    // 3. Evaluate ONLY the Top-2 Experts (Sparse 2/8 compute!)
    this.moeSumBuf.set(this.ln1Buf);
    for (let k = 0; k < 2; k++) {
      const e = activePair[k];
      const gw = topWeights[k];
      const w1 = this.expW1[e];
      const b1 = this.expB1[e];
      for (let m = 0; m < WORLD_COG_EXP_H; m++) {
        let s = b1[m];
        const off = m * WORLD_COG_H_DIM;
        for (let h = 0; h < WORLD_COG_H_DIM; h++) s += w1[off + h] * this.ln1Buf[h];
        this.expMidBuf[m] = silu(s);
      }
      const w2 = this.expW2[e];
      const b2 = this.expB2[e];
      for (let h = 0; h < WORLD_COG_H_DIM; h++) {
        let s = b2[h];
        const off = h * WORLD_COG_EXP_H;
        for (let m = 0; m < WORLD_COG_EXP_H; m++) s += w2[off + m] * this.expMidBuf[m];
        this.moeSumBuf[h] += gw * s;
      }
    }

    // 4. Post-MoE LayerNorm + Heads
    layerNormInPlace(this.moeSumBuf, this.ln2G, this.ln2B, this.hiddenOut);
    for (let i = 0; i < 256; i++) this.lastHidden256[i] = this.hiddenOut[i];

    for (let a = 0; a < WORLD_COG_ATTN_DIM; a++) {
      let s = this.bAttn[a];
      const off = a * WORLD_COG_H_DIM;
      for (let h = 0; h < WORLD_COG_H_DIM; h++) s += this.wAttn[off + h] * this.hiddenOut[h];
      this.attnOut[a] = 1 / (1 + Math.exp(-clamp(s, -12, 12)));
    }
    this.lastObjectCuriosity.set(this.attnOut);

    for (let em = 0; em < WORLD_COG_EMO_DIM; em++) {
      let s = this.bEmo[em];
      const off = em * WORLD_COG_H_DIM;
      for (let h = 0; h < WORLD_COG_H_DIM; h++) s += this.wEmo[off + h] * this.hiddenOut[h];
      this.emoOut[em] = Math.tanh(s) * 0.25;
    }

    for (let ac = 0; ac < WORLD_COG_ACT_DIM; ac++) {
      let s = this.bAct[ac];
      const off = ac * WORLD_COG_H_DIM;
      for (let h = 0; h < WORLD_COG_H_DIM; h++) s += this.wAct[off + h] * this.hiddenOut[h];
      this.actLogits[ac] = s;
    }
    softmax(this.actLogits, this.actProbs);

    for (let r = 0; r < WORLD_COG_REL_DIM; r++) {
      let s = this.bRel[r];
      const off = r * WORLD_COG_H_DIM;
      for (let h = 0; h < WORLD_COG_H_DIM; h++) s += this.wRel[off + h] * this.hiddenOut[h];
      this.relOut[r] = Math.tanh(s);
    }

    const latencyMs = Math.max(
      0.2,
      Number(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0).toFixed(2)),
    );
    this.lastForwardMs = latencyMs;

    return {
      hidden512: this.hiddenOut,
      hidden384: this.hiddenOut.subarray(0, 384),
      gateProbs: this.gateProbs,
      activeExperts: activePair,
      objectCuriosity: this.attnOut,
      emotionShifts: this.emoOut,
      actionProbs: this.actProbs,
      relevanceScores: this.relOut,
      latencyMs,
    };
  }

  public trainOnline(params: {
    clip768?: Float32Array;
    clip512?: Float32Array;
    semantic256: Float32Array;
    world96?: Float32Array;
    world64?: Float32Array;
    drives32?: Float32Array;
    drives16?: Float32Array;
    targetObjectIdx?: number;
    targetActionIdx?: number;
    reward?: number;
    lr?: number;
  }): number {
    const lr = params.lr ?? 0.025;
    const clip = params.clip768 ?? params.clip512 ?? new Float32Array(EYES_EMBED_DIM);
    const world = params.world96 ?? params.world64 ?? new Float32Array(WORLD_STATE_DIM);
    const drives = params.drives32 ?? params.drives16 ?? new Float32Array(WORLD_DRIVES_DIM);
    const res = this.forward(clip, params.semantic256, world, drives);
    let loss = 0;
    let terms = 0;

    if (
      typeof params.targetObjectIdx === 'number' &&
      params.targetObjectIdx >= 0 &&
      params.targetObjectIdx < WORLD_COG_ATTN_DIM
    ) {
      const idx = params.targetObjectIdx;
      const err = res.objectCuriosity[idx] - 0.92;
      loss += err * err;
      terms += 1;
      if (!this.frozenLayers.has('world_cog_attn')) {
        const g = err * res.objectCuriosity[idx] * (1 - res.objectCuriosity[idx]);
        const off = idx * WORLD_COG_H_DIM;
        for (let h = 0; h < WORLD_COG_H_DIM; h++) {
          this.wAttn[off + h] = clamp(this.wAttn[off + h] - lr * g * res.hidden512[h], -4, 4);
        }
        this.bAttn[idx] = clamp(this.bAttn[idx] - lr * g * 0.5, -4, 4);
      }
    }

    if (
      typeof params.targetActionIdx === 'number' &&
      params.targetActionIdx >= 0 &&
      params.targetActionIdx < WORLD_COG_ACT_DIM
    ) {
      const idx = params.targetActionIdx;
      loss += -Math.log(Math.max(1e-6, res.actionProbs[idx]));
      terms += 1;
      if (!this.frozenLayers.has('world_cog_act')) {
        const sign = typeof params.reward === 'number' ? clamp(params.reward, -1, 1) : 1;
        for (let a = 0; a < WORLD_COG_ACT_DIM; a++) {
          const g = (res.actionProbs[a] - (a === idx ? 1 : 0)) * (sign >= 0 ? 1 : -0.5);
          const off = a * WORLD_COG_H_DIM;
          for (let h = 0; h < WORLD_COG_H_DIM; h++) {
            this.wAct[off + h] = clamp(this.wAct[off + h] - lr * g * res.hidden512[h], -4, 4);
          }
          this.bAct[a] = clamp(this.bAct[a] - lr * g * 0.5, -4, 4);
        }
      }
    }

    const topE = res.activeExperts[0];
    if (!this.frozenLayers.has(`world_cog_exp${topE}_w2`)) {
      const w2 = this.expW2[topE];
      const hebbLr = lr * 0.012;
      for (let h = 0; h < WORLD_COG_H_DIM; h += 2) {
        const post = res.hidden512[h];
        const off = h * WORLD_COG_EXP_H;
        for (let m = 0; m < WORLD_COG_EXP_H; m += 4) {
          w2[off + m] = clamp(
            w2[off + m] + hebbLr * (post * this.expMidBuf[m] - w2[off + m] * post * post),
            -3,
            3,
          );
        }
      }
    }

    const avgLoss = terms > 0 ? loss / terms : this.lastLoss;
    this.trainSteps += 1;
    this.lastLoss = Number((this.lastLoss * 0.72 + avgLoss * 0.28).toFixed(4));
    return avgLoss;
  }

  public getLayerSlice(layerId: string): Float32Array | null {
    switch (layerId) {
      case 'world_cog_win':
        return this.wIn;
      case 'world_cog_gate':
        return this.wGate;
      case 'world_cog_exp0_w1':
        return this.expW1[0];
      case 'world_cog_exp0_w2':
        return this.expW2[0];
      case 'world_cog_exp1_w1':
        return this.expW1[1];
      case 'world_cog_exp1_w2':
        return this.expW2[1];
      case 'world_cog_attn':
        return this.wAttn;
      case 'world_cog_emo':
        return this.wEmo;
      case 'world_cog_act':
        return this.wAct;
      case 'world_cog_rel':
        return this.wRel;
      default:
        return null;
    }
  }

  public exportBinaryWeights(): Record<string, Float32Array> {
    const out: Record<string, Float32Array> = {
      wIn: new Float32Array(this.wIn),
      bIn: new Float32Array(this.bIn),
      ln1G: new Float32Array(this.ln1G),
      ln1B: new Float32Array(this.ln1B),
      wGate: new Float32Array(this.wGate),
      bGate: new Float32Array(this.bGate),
      ln2G: new Float32Array(this.ln2G),
      ln2B: new Float32Array(this.ln2B),
      wAttn: new Float32Array(this.wAttn),
      bAttn: new Float32Array(this.bAttn),
      wEmo: new Float32Array(this.wEmo),
      bEmo: new Float32Array(this.bEmo),
      wAct: new Float32Array(this.wAct),
      bAct: new Float32Array(this.bAct),
      wRel: new Float32Array(this.wRel),
      bRel: new Float32Array(this.bRel),
    };
    for (let e = 0; e < WORLD_COG_EXPERTS; e++) {
      out[`exp${e}W1`] = new Float32Array(this.expW1[e]);
      out[`exp${e}B1`] = new Float32Array(this.expB1[e]);
      out[`exp${e}W2`] = new Float32Array(this.expW2[e]);
      out[`exp${e}B2`] = new Float32Array(this.expB2[e]);
    }
    return out;
  }

  public importBinaryWeights(
    weights: Record<string, Float32Array>,
    meta?: { trainSteps?: number; lastLoss?: number; frozenLayers?: string[] },
  ): boolean {
    if (!weights.wIn || weights.wIn.length !== this.wIn.length) return false;
    const copyIf = (dst: Float32Array, src?: Float32Array) => {
      if (src && src.length === dst.length) dst.set(src);
    };
    copyIf(this.wIn, weights.wIn);
    copyIf(this.bIn, weights.bIn);
    copyIf(this.ln1G, weights.ln1G);
    copyIf(this.ln1B, weights.ln1B);
    copyIf(this.wGate, weights.wGate);
    copyIf(this.bGate, weights.bGate);
    for (let e = 0; e < WORLD_COG_EXPERTS; e++) {
      copyIf(this.expW1[e], weights[`exp${e}W1`]);
      copyIf(this.expB1[e], weights[`exp${e}B1`]);
      copyIf(this.expW2[e], weights[`exp${e}W2`]);
      copyIf(this.expB2[e], weights[`exp${e}B2`]);
    }
    copyIf(this.ln2G, weights.ln2G);
    copyIf(this.ln2B, weights.ln2B);
    copyIf(this.wAttn, weights.wAttn);
    copyIf(this.bAttn, weights.bAttn);
    copyIf(this.wEmo, weights.wEmo);
    copyIf(this.bEmo, weights.bEmo);
    copyIf(this.wAct, weights.wAct);
    copyIf(this.bAct, weights.bAct);
    copyIf(this.wRel, weights.wRel);
    copyIf(this.bRel, weights.bRel);
    if (meta) {
      this.trainSteps = Number(meta.trainSteps) || 0;
      this.lastLoss = Number(meta.lastLoss) || 0.58;
      this.frozenLayers = new Set(Array.isArray(meta.frozenLayers) ? meta.frozenLayers : []);
    }
    return true;
  }
}

// ============================================================================
// Tier B3: ~1.09M-Parameter Associative Episodic & Social Memory Network
// Residual MLP (512 -> 1024 -> 512) + Preference/Affinity(48) + Recall Gate(32)
// Trained online via AdamW + Hebbian updates on drawings, nicknames/facts, pats/pokes & play.
// ============================================================================
export class MiEpisodicMemoryNet {
  public w1 = new Float32Array(EPISODIC_H_DIM * EPISODIC_IN_DIM); // 524,288
  public b1 = new Float32Array(EPISODIC_H_DIM); // 1,024
  public ln1G = new Float32Array(EPISODIC_H_DIM); // 1,024
  public ln1B = new Float32Array(EPISODIC_H_DIM); // 1,024

  public w2 = new Float32Array(EPISODIC_OUT_DIM * EPISODIC_H_DIM); // 524,288
  public b2 = new Float32Array(EPISODIC_OUT_DIM); // 512
  public ln2G = new Float32Array(EPISODIC_OUT_DIM); // 512
  public ln2B = new Float32Array(EPISODIC_OUT_DIM); // 512

  public wPref = new Float32Array(EPISODIC_PREF_DIM * EPISODIC_OUT_DIM); // 24,576
  public bPref = new Float32Array(EPISODIC_PREF_DIM); // 48
  public wGate = new Float32Array(EPISODIC_GATE_DIM * EPISODIC_OUT_DIM); // 16,384
  public bGate = new Float32Array(EPISODIC_GATE_DIM); // 32

  // First-moment AdamW buffer for Preference head
  private mPref = new Float32Array(EPISODIC_PREF_DIM * EPISODIC_OUT_DIM);

  public frozenLayers = new Set<string>();
  public trainSteps = 0;
  public lastLoss = 0.42;
  public lastForwardMs = 1.2;
  public lastAffinityScore = 0.25;
  public topicAffinities: Record<string, number> = {};

  // Scratch buffers
  private inBuf = new Float32Array(EPISODIC_IN_DIM);
  private h1Pre = new Float32Array(EPISODIC_H_DIM);
  private h1Out = new Float32Array(EPISODIC_H_DIM);
  private h2Pre = new Float32Array(EPISODIC_OUT_DIM);
  private memOut = new Float32Array(EPISODIC_OUT_DIM);
  private prefOut = new Float32Array(EPISODIC_PREF_DIM);
  private recallOut = new Float32Array(EPISODIC_GATE_DIM);

  constructor(seed = 109403) {
    this.initWeights(seed);
  }

  public getParamCount(): number {
    return (
      this.w1.length +
      this.b1.length +
      this.ln1G.length +
      this.ln1B.length +
      this.w2.length +
      this.b2.length +
      this.ln2G.length +
      this.ln2B.length +
      this.wPref.length +
      this.bPref.length +
      this.wGate.length +
      this.bGate.length
    );
  }

  public initWeights(seed = 109403): void {
    const rng = createMulberry32(seed);
    fillXavier(this.w1, EPISODIC_IN_DIM, EPISODIC_H_DIM, rng);
    this.b1.fill(0);
    this.ln1G.fill(1);
    this.ln1B.fill(0);

    fillXavier(this.w2, EPISODIC_H_DIM, EPISODIC_OUT_DIM, rng);
    for (let i = 0; i < this.w2.length; i++) this.w2[i] *= 0.35;
    this.b2.fill(0);
    this.ln2G.fill(1);
    this.ln2B.fill(0);

    fillXavier(this.wPref, EPISODIC_OUT_DIM, EPISODIC_PREF_DIM, rng);
    this.bPref.fill(0);
    fillXavier(this.wGate, EPISODIC_OUT_DIM, EPISODIC_GATE_DIM, rng);
    this.bGate.fill(0);
    this.mPref.fill(0);
    this.trainSteps = 0;
    this.lastLoss = 0.42;
    this.lastAffinityScore = 0.25;
    this.topicAffinities = {};
  }

  public resetToNewborn(): void {
    this.frozenLayers.clear();
    this.initWeights(109403);
  }

  public forward(
    semanticKey256: Float32Array,
    worldState256: Float32Array,
  ): EpisodicMemoryForwardResult {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.inBuf.fill(0);
    const nSem = Math.min(256, semanticKey256.length);
    for (let i = 0; i < nSem; i++) this.inBuf[i] = semanticKey256[i];
    const nW = Math.min(256, worldState256.length);
    for (let i = 0; i < nW; i++) this.inBuf[256 + i] = worldState256[i];

    // 1. 512 -> 1024 + LayerNorm + SiLU
    for (let h = 0; h < EPISODIC_H_DIM; h++) {
      let s = this.b1[h];
      const off = h * EPISODIC_IN_DIM;
      for (let i = 0; i < EPISODIC_IN_DIM; i++) {
        const v = this.inBuf[i];
        if (v !== 0) s += this.w1[off + i] * v;
      }
      this.h1Pre[h] = s;
    }
    layerNormInPlace(this.h1Pre, this.ln1G, this.ln1B, this.h1Out);
    for (let h = 0; h < EPISODIC_H_DIM; h++) {
      this.h1Out[h] = silu(this.h1Out[h]);
    }

    // 2. 1024 -> 512 + Residual Skip + LayerNorm
    for (let o = 0; o < EPISODIC_OUT_DIM; o++) {
      let s = this.b2[o];
      const off = o * EPISODIC_H_DIM;
      for (let h = 0; h < EPISODIC_H_DIM; h++) s += this.w2[off + h] * this.h1Out[h];
      this.h2Pre[o] = this.inBuf[o] + s;
    }
    layerNormInPlace(this.h2Pre, this.ln2G, this.ln2B, this.memOut);

    // 3. Preference/Affinity Head (48) + Recall Gate Head (32)
    let prefSum = 0;
    for (let p = 0; p < EPISODIC_PREF_DIM; p++) {
      let s = this.bPref[p];
      const off = p * EPISODIC_OUT_DIM;
      for (let o = 0; o < EPISODIC_OUT_DIM; o++) s += this.wPref[off + o] * this.memOut[o];
      const v = Math.tanh(s);
      this.prefOut[p] = v;
      if (p < 8) prefSum += v;
    }

    for (let g = 0; g < EPISODIC_GATE_DIM; g++) {
      let s = this.bGate[g];
      const off = g * EPISODIC_OUT_DIM;
      for (let o = 0; o < EPISODIC_OUT_DIM; o++) s += this.wGate[off + o] * this.memOut[o];
      this.recallOut[g] = 1 / (1 + Math.exp(-clamp(s, -12, 12)));
    }

    const affinityScore = Number(clamp(prefSum / 8, -1, 1).toFixed(3));
    this.lastAffinityScore = affinityScore;
    const latencyMs = Math.max(
      0.15,
      Number(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0).toFixed(2)),
    );
    this.lastForwardMs = latencyMs;

    return {
      memoryState512: this.memOut,
      preferences48: this.prefOut,
      recallGates32: this.recallOut,
      affinityScore,
      latencyMs,
    };
  }

  /**
   * Online AdamW + Hebbian associative memory update when user teaches a drawing/fact,
   * pats/pokes Mi, or plays a game/toy.
   */
  public trainOnline(params: {
    semanticKey256: Float32Array;
    worldState256: Float32Array;
    topicSlot?: number;
    topicLabel?: string;
    affinityTarget: number; // -1..1 (positive for pats/teaching/play, negative for rapid poke/scold)
    recallSalience?: number; // 0..1
    lr?: number;
  }): number {
    const lr = params.lr ?? 0.025;
    const wd = 0.0004;
    const beta1 = 0.85;
    const res = this.forward(params.semanticKey256, params.worldState256);

    const slot =
      typeof params.topicSlot === 'number'
        ? Math.abs(Math.floor(params.topicSlot)) % EPISODIC_PREF_DIM
        : params.topicLabel
          ? this.hashTopicSlot(params.topicLabel)
          : 0;
    const targetAff = clamp(params.affinityTarget, -1, 1);
    const err = res.preferences48[slot] - targetAff;
    let loss = err * err;

    if (!this.frozenLayers.has('episodic_pref')) {
      const g = err * (1 - res.preferences48[slot] * res.preferences48[slot]);
      const off = slot * EPISODIC_OUT_DIM;
      for (let o = 0; o < EPISODIC_OUT_DIM; o++) {
        const idx = off + o;
        const grad = g * res.memoryState512[o];
        this.mPref[idx] = beta1 * this.mPref[idx] + (1 - beta1) * grad;
        this.wPref[idx] = clamp(
          this.wPref[idx] * (1 - lr * wd) - lr * this.mPref[idx],
          -4,
          4,
        );
      }
      this.bPref[slot] = clamp(this.bPref[slot] - lr * g * 0.5, -4, 4);
    }

    if (typeof params.recallSalience === 'number' && !this.frozenLayers.has('episodic_gate')) {
      const gSlot = slot % EPISODIC_GATE_DIM;
      const targetGate = clamp(params.recallSalience, 0.05, 0.98);
      const gErr = res.recallGates32[gSlot] - targetGate;
      loss += gErr * gErr;
      const grad = gErr * res.recallGates32[gSlot] * (1 - res.recallGates32[gSlot]);
      const off = gSlot * EPISODIC_OUT_DIM;
      for (let o = 0; o < EPISODIC_OUT_DIM; o++) {
        this.wGate[off + o] = clamp(
          this.wGate[off + o] - lr * grad * res.memoryState512[o],
          -4,
          4,
        );
      }
      this.bGate[gSlot] = clamp(this.bGate[gSlot] - lr * grad * 0.5, -4, 4);
    }

    // Fast Oja-Hebbian associative binding inside W2 (stores episodic co-activations cleanly)
    if (!this.frozenLayers.has('episodic_w2')) {
      const hebbLr = lr * 0.012 * (targetAff >= 0 ? 1 : 0.45);
      for (let o = 0; o < EPISODIC_OUT_DIM; o += 2) {
        const post = res.memoryState512[o];
        const off = o * EPISODIC_H_DIM;
        for (let h = 0; h < EPISODIC_H_DIM; h += 8) {
          const wVal = this.w2[off + h];
          this.w2[off + h] = clamp(
            wVal + hebbLr * (post * this.h1Out[h] - wVal * post * post),
            -3,
            3,
          );
        }
      }
    }

    if (params.topicLabel) {
      const clean = params.topicLabel.trim().toLowerCase().slice(0, 28);
      if (clean) {
        const prev = this.topicAffinities[clean] ?? 0;
        this.topicAffinities[clean] = Number(
          clamp(prev * 0.65 + targetAff * 0.35, -1, 1).toFixed(2),
        );
        const keys = Object.keys(this.topicAffinities);
        if (keys.length > 24) {
          delete this.topicAffinities[keys[0]];
        }
      }
    }

    this.trainSteps += 1;
    this.lastLoss = Number((this.lastLoss * 0.75 + loss * 0.25).toFixed(4));
    return loss;
  }

  public getTopLikedTopics(limit = 4): Array<{ topic: string; affinity: number }> {
    return Object.entries(this.topicAffinities)
      .filter(([, v]) => v > 0.15)
      .sort((a, b) => b[1] - a[1])
      .slice(0, limit)
      .map(([topic, affinity]) => ({ topic, affinity }));
  }

  private hashTopicSlot(label: string): number {
    let h = 2166136261;
    for (let i = 0; i < label.length; i++) {
      h ^= label.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return (h >>> 0) % EPISODIC_PREF_DIM;
  }

  public getLayerSlice(layerId: string): Float32Array | null {
    switch (layerId) {
      case 'episodic_w1':
        return this.w1;
      case 'episodic_w2':
        return this.w2;
      case 'episodic_pref':
        return this.wPref;
      case 'episodic_gate':
        return this.wGate;
      default:
        return null;
    }
  }

  public exportBinaryWeights(): Record<string, Float32Array> {
    return {
      w1: new Float32Array(this.w1),
      b1: new Float32Array(this.b1),
      ln1G: new Float32Array(this.ln1G),
      ln1B: new Float32Array(this.ln1B),
      w2: new Float32Array(this.w2),
      b2: new Float32Array(this.b2),
      ln2G: new Float32Array(this.ln2G),
      ln2B: new Float32Array(this.ln2B),
      wPref: new Float32Array(this.wPref),
      bPref: new Float32Array(this.bPref),
      wGate: new Float32Array(this.wGate),
      bGate: new Float32Array(this.bGate),
    };
  }

  public importBinaryWeights(
    weights: Record<string, Float32Array>,
    meta?: {
      trainSteps?: number;
      lastLoss?: number;
      frozenLayers?: string[];
      topicAffinities?: Record<string, number>;
    },
  ): boolean {
    if (!weights.w1 || weights.w1.length !== this.w1.length) return false;
    const copyIf = (dst: Float32Array, src?: Float32Array) => {
      if (src && src.length === dst.length) dst.set(src);
    };
    copyIf(this.w1, weights.w1);
    copyIf(this.b1, weights.b1);
    copyIf(this.ln1G, weights.ln1G);
    copyIf(this.ln1B, weights.ln1B);
    copyIf(this.w2, weights.w2);
    copyIf(this.b2, weights.b2);
    copyIf(this.ln2G, weights.ln2G);
    copyIf(this.ln2B, weights.ln2B);
    copyIf(this.wPref, weights.wPref);
    copyIf(this.bPref, weights.bPref);
    copyIf(this.wGate, weights.wGate);
    copyIf(this.bGate, weights.bGate);
    if (meta) {
      this.trainSteps = Number(meta.trainSteps) || 0;
      this.lastLoss = Number(meta.lastLoss) || 0.42;
      this.frozenLayers = new Set(Array.isArray(meta.frozenLayers) ? meta.frozenLayers : []);
      if (meta.topicAffinities && typeof meta.topicAffinities === 'object') {
        this.topicAffinities = { ...meta.topicAffinities };
      }
    }
    return true;
  }
}
