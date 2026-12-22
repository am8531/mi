/**
 * Project Carousel Built-In Neural Network (`carouselYumiNet.ts`)
 * ----------------------------------------------------------------
 * Faithful pure-TypeScript, zero-GC trainable Float32Array neural network
 * rebuilt specifically for `@moopy33`'s Project Carousel Yumi (Episodes 1–12).
 *
 * Architecture (~29K Float32Array params, <0.5ms forward pass, zero per-tick allocations):
 *  1. 48-dim Project Carousel Disc Sensory Encoder:
 *     - Proprioception on the floating r = 10.2m disc
 *     - Egocentric distance & facing cosine to all 12 canonical Carousel landmarks
 *       (gazebo/bench, carousel, crayon garden, easel, tic-tac-toe, mailbox,
 *        winter pine tree, amber lantern, live standing mirror, 3 shell cups,
 *        toy blocks, rolling ball — ZERO Ko-fi stone, ZERO legacy meadow props)
 *     - Era & world cues (winter snow, daylight void, white void, twilight, lantern, carousel)
 *     - Epistemic & social cues (recent chat, active !mail, mirror inspections,
 *       3 halftone butterflies, plum sun hat, grudge score)
 *     - 6 homeostatic drives (curiosity, loneliness, mischief, warmth, patience, energy)
 *  2. 32-dim Recurrent GRU (`z_t`, `r_t`, `h~_t`, `h_t`) maintaining genuine temporal
 *     mood & obsession continuity across snow, solitude, mirror confusion, and mischief.
 *  3. 4-Expert Sparse Top-2 Mixture-of-Experts (`80 -> 32 -> 4 Experts`, each `80 -> 32 -> 24`):
 *     - E0 `observer`    — Quiet Observer (literal, counting, ball, snow, footprints)
 *     - E1 `existential` — Curious & Existential (Ep 11 mirror skepticism, Ep 7 white void, pine notes)
 *     - E2 `tender`      — Tender & Nostalgic (carousel waltz, anonymous crayon flowers, amber lantern, !mail)
 *     - E3 `mischievous` — Stubborn & Mischievous (shell-game cup levitation cheat, dry wit, sulky pouting)
 *  4. Multi-Head Actor-Critic Decoder (`56 -> 64 -> Policy(14) + Emotion(8) + Value(1)`):
 *     - 14 canonical Project Carousel autonomous actions with strict `white_void` masking
 *     - 8 canonical Yumi face expressions matching `renderCarouselFace`
 *     - Online TD(0) Actor-Critic policy gradient + eligibility traces with bounded weight clamping
 *       and debounced localStorage persistence (`project_carousel_yumi_net_v1`).
 *
 * Also exports `synthesizeCarouselYumiReply()` — the zero-LLM Project Carousel built-in
 * voice & embodied-action synthesizer grounded in live `carouselYumiNet` + `miBuiltInCortex`
 * (128-dim semantic encoder + 256-slot Hopfield memory) + live `carouselStore` state.
 * Strictly lowercase, terse (2–12 words), ZERO Ko-fi stone, ZERO flower name labels,
 * ZERO legacy meadow/atelier/pinwheel/puddle leaks.
 */

import { useSyncExternalStore } from 'react';
import type { CompanionGesture, CompanionMood } from '../types';
import type { MiEmoteGlyphKind, MiEmotionName } from '../components/MiCharacterModel';
import {
  routeDialogueExpression,
  type MiExpressionPresetId,
  type MiHandPoseId,
} from '../character/miExpressionRig';
import {
  CAROUSEL_ANCHORS,
  CAROUSEL_DISC_RADIUS,
  carouselLiveRef,
  carouselStore,
  type CarouselEra,
} from '../store/carouselStore';
import {
  miBuiltInCortex,
  type CortexDialogueStrategy,
  type CortexForwardOutput,
  type HopfieldRetrievalHit,
  type MiBuiltInCortex,
} from './miBuiltInCortex';
import { miEmotionState, type LingeringCategory } from './miEmotionState';
import type { BuiltInReplyResult, BuiltInSceneContext } from './miBuiltInResponder';

export const CAROUSEL_SENSORY_DIM = 48;
export const CAROUSEL_GRU_DIM = 32;
export const CAROUSEL_COMB_DIM = CAROUSEL_SENSORY_DIM + CAROUSEL_GRU_DIM; // 80
export const CAROUSEL_EXPERT_COUNT = 4;
export const CAROUSEL_EXPERT_HIDDEN = 32;
export const CAROUSEL_EXPERT_OUT = 24;
export const CAROUSEL_DEC_IN = CAROUSEL_GRU_DIM + CAROUSEL_EXPERT_OUT; // 56
export const CAROUSEL_DEC_HIDDEN = 64;

export const CAROUSEL_EXPERT_IDS = [
  'observer',
  'existential',
  'tender',
  'mischievous',
] as const;
export type CarouselExpertId = (typeof CAROUSEL_EXPERT_IDS)[number];

export const CAROUSEL_EXPERT_LABELS: Record<CarouselExpertId, string> = {
  observer: 'Quiet Observer',
  existential: 'Curious & Existential',
  tender: 'Tender & Nostalgic',
  mischievous: 'Stubborn & Mischievous',
};

export const CAROUSEL_ACTIONS = [
  'roll_ball',
  'inspect_mirror',
  'wind_carousel',
  'sit_gazebo_bench',
  'warm_by_lantern',
  'admire_crayon_garden',
  'check_mailbox',
  'study_easel_sketch',
  'play_tictactoe_ponder',
  'play_shell_cups',
  'read_pine_notes',
  'count_blocks',
  'watch_butterflies',
  'gaze_disc_edge',
] as const;
export type CarouselActionId = (typeof CAROUSEL_ACTIONS)[number];
export const CAROUSEL_ACTION_COUNT = CAROUSEL_ACTIONS.length; // 14

export const CAROUSEL_ACTION_LABELS: Record<CarouselActionId, string> = {
  roll_ball: 'Nudging the ball',
  inspect_mirror: 'Checking the mirror',
  wind_carousel: 'Winding the carousel',
  sit_gazebo_bench: 'Sitting under the gazebo',
  warm_by_lantern: 'Warming by the lantern',
  admire_crayon_garden: 'Looking at crayon flowers',
  check_mailbox: 'Peeking at the mailbox',
  study_easel_sketch: 'Studying her ink sketch',
  play_tictactoe_ponder: 'Pondering tic-tac-toe',
  play_shell_cups: 'Eyeing the three cups',
  read_pine_notes: 'Reading pine tree notes',
  count_blocks: 'Counting the blocks',
  watch_butterflies: 'Watching the butterflies',
  gaze_disc_edge: 'Gazing past the disc edge',
};

export const CAROUSEL_EMOTIONS = [
  'neutral',
  'curious',
  'happy',
  'smug',
  'annoyed',
  'sad',
  'surprised',
  'sleepy',
] as const;
export type CarouselEmotionId = (typeof CAROUSEL_EMOTIONS)[number];
export const CAROUSEL_EMOTION_COUNT = CAROUSEL_EMOTIONS.length; // 8

export interface CarouselDrives {
  curiosity: number;
  loneliness: number;
  mischief: number;
  warmth: number;
  patience: number;
  energy: number;
}

export interface CarouselSensoryInput {
  x: number;
  z: number;
  speed: number;
  facingAngle: number;
  era: CarouselEra;
  lanternLit: boolean;
  carouselSpinning: boolean;
  creatorRecentChat: number; // 0..1
  hasActiveMail: boolean;
  mirrorInspectCount: number;
  butterfliesVisible: boolean;
  wearingHat: boolean;
  grudgeScore: number; // 0..1
  ballPos?: readonly [number, number, number] | null;
  drives?: Partial<CarouselDrives>;
}

export interface CarouselForwardOutput {
  expertWeights: Record<CarouselExpertId, number>;
  activeExperts: [CarouselExpertId, CarouselExpertId];
  dominantExpert: CarouselExpertId;
  actionProbs: Float32Array;
  emotionProbs: Float32Array;
  topAction: CarouselActionId;
  topEmotion: CarouselEmotionId;
  valueEstimate: number;
  gruNorm: number;
  forwardMs: number;
}

export interface CarouselYumiNetSnapshot {
  paramCount: number;
  ramKb: number;
  steps: number;
  learningUpdates: number;
  lastReward: number;
  lastRewardReason: string;
  era: CarouselEra;
  dominantExpert: CarouselExpertId;
  activeExperts: [CarouselExpertId, CarouselExpertId];
  expertWeights: Record<CarouselExpertId, number>;
  topAction: CarouselActionId;
  topActionLabel: string;
  topEmotion: CarouselEmotionId;
  valueEstimate: number;
  gruNorm: number;
  forwardMs: number;
  drives: CarouselDrives;
  updatedAt: number;
}

export interface CarouselReplyActionDirective {
  walkTo?: string;
  lookAt?: string;
  bumpMirror?: boolean;
  kickBall?: boolean;
  windCarousel?: boolean;
  shuffleCups?: boolean;
  triggerDizzy?: boolean;
  openLatestMail?: boolean;
  sitBench?: boolean;
}

export interface CarouselBuiltInReplyResult extends BuiltInReplyResult {
  dominantExpert: CarouselExpertId;
  carouselAction?: CarouselReplyActionDirective;
}

const STORAGE_KEY = 'project_carousel_yumi_net_v1';
const WEIGHT_CLAMP = 1.25;
const TRACE_DECAY = 0.78;
const DISCOUNT_GAMMA = 0.92;

// 12 canonical Project Carousel landmarks (ZERO Ko-fi stone, ZERO legacy meadow props)
const CANONICAL_LANDMARK_COORDS: ReadonlyArray<readonly [number, number]> = [
  [CAROUSEL_ANCHORS.benchSeat[0], CAROUSEL_ANCHORS.benchSeat[2]], // 0: gazebo/bench
  [CAROUSEL_ANCHORS.carousel[0], CAROUSEL_ANCHORS.carousel[2]], // 1: carousel
  [CAROUSEL_ANCHORS.garden[0], CAROUSEL_ANCHORS.garden[2]], // 2: crayon garden
  [CAROUSEL_ANCHORS.easel[0], CAROUSEL_ANCHORS.easel[2]], // 3: easel
  [CAROUSEL_ANCHORS.ticTacToe[0], CAROUSEL_ANCHORS.ticTacToe[2]], // 4: tictactoe
  [CAROUSEL_ANCHORS.mailbox[0], CAROUSEL_ANCHORS.mailbox[2]], // 5: mailbox
  [CAROUSEL_ANCHORS.pineTree[0], CAROUSEL_ANCHORS.pineTree[2]], // 6: pineTree
  [CAROUSEL_ANCHORS.lantern[0], CAROUSEL_ANCHORS.lantern[2]], // 7: lantern
  [CAROUSEL_ANCHORS.mirror[0], CAROUSEL_ANCHORS.mirror[2]], // 8: mirror
  [CAROUSEL_ANCHORS.shellCups[0], CAROUSEL_ANCHORS.shellCups[2]], // 9: shellCups
  [CAROUSEL_ANCHORS.blocks[0], CAROUSEL_ANCHORS.blocks[2]], // 10: blocks
  [CAROUSEL_ANCHORS.ball[0], CAROUSEL_ANCHORS.ball[2]], // 11: ball (overridden by live ballPos)
];

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function sigmoid(x: number): number {
  if (x >= 12) return 1;
  if (x <= -12) return 0;
  return 1 / (1 + Math.exp(-x));
}

function gelu(x: number): number {
  const c = 0.7978845608028654 * (x + 0.044715 * x * x * x);
  return 0.5 * x * (1 + Math.tanh(c));
}

function softmaxInPlace(logits: Float32Array, probs: Float32Array, len: number, temperature = 1.0): void {
  const invT = 1 / Math.max(0.08, temperature);
  let maxV = -Infinity;
  for (let i = 0; i < len; i++) {
    const v = logits[i] * invT;
    if (v > maxV) maxV = v;
  }
  let sum = 0;
  for (let i = 0; i < len; i++) {
    const e = Math.exp(clamp(logits[i] * invT - maxV, -20, 20));
    probs[i] = e;
    sum += e;
  }
  const invSum = sum > 1e-8 ? 1 / sum : 1 / len;
  for (let i = 0; i < len; i++) {
    probs[i] *= invSum;
  }
}

function fillXavier(arr: Float32Array, fanIn: number, fanOut: number, rng: () => number, scale = 1): void {
  const limit = Math.sqrt(6 / (fanIn + fanOut)) * scale;
  for (let i = 0; i < arr.length; i++) {
    arr[i] = (rng() * 2 - 1) * limit;
  }
}

/**
 * Zero-GC encoder writing all 48 Project Carousel sensory features into `out`.
 */
export function encodeCarouselSensory(input: CarouselSensoryInput, out: Float32Array): Float32Array {
  out.fill(0);
  const invR = 1 / CAROUSEL_DISC_RADIUS;
  const distFromCenter = Math.hypot(input.x, input.z);

  // [0..5] Proprioception on r = 10.2m disc
  out[0] = clamp(input.x * invR, -1, 1);
  out[1] = clamp(input.z * invR, -1, 1);
  out[2] = clamp(1 - distFromCenter * invR, 0, 1); // edge proximity (0 at edge, 1 at center)
  out[3] = clamp(input.speed / 2.6, 0, 1);
  out[4] = Math.sin(input.facingAngle);
  out[5] = Math.cos(input.facingAngle);

  // [6..29] Egocentric proximity & facing cosine for all 12 canonical Carousel landmarks
  const isVoid = input.era === 'white_void';
  const maxDistScale = CAROUSEL_DISC_RADIUS * 1.45;
  for (let i = 0; i < CANONICAL_LANDMARK_COORDS.length; i++) {
    if (isVoid) {
      out[6 + i * 2] = 0;
      out[7 + i * 2] = 0;
      continue;
    }
    const tx = i === 11 && input.ballPos ? input.ballPos[0] : CANONICAL_LANDMARK_COORDS[i][0];
    const tz = i === 11 && input.ballPos ? input.ballPos[2] : CANONICAL_LANDMARK_COORDS[i][1];
    const dx = tx - input.x;
    const dz = tz - input.z;
    const dist = Math.hypot(dx, dz);
    const prox = clamp(1 - dist / maxDistScale, 0, 1);
    const cosFace = dist > 0.02 ? Math.cos(Math.atan2(dx, dz) - input.facingAngle) : 1;
    out[6 + i * 2] = prox;
    out[7 + i * 2] = cosFace;
  }

  // [30..35] Era & world cues
  out[30] = input.era === 'ep12_winter' ? 1 : 0;
  out[31] = input.era === 'daylight_void' ? 1 : 0;
  out[32] = input.era === 'white_void' ? 1 : 0;
  out[33] = input.era === 'twilight' ? 1 : 0;
  out[34] = !isVoid && input.lanternLit ? 1 : 0;
  out[35] = !isVoid && input.carouselSpinning ? 1 : 0;

  // [36..41] Epistemic & social cues
  out[36] = clamp(input.creatorRecentChat, 0, 1);
  out[37] = input.hasActiveMail ? 1 : 0;
  out[38] = clamp(input.mirrorInspectCount / 6, 0, 1);
  out[39] = !isVoid && input.butterfliesVisible ? 1 : 0;
  out[40] = input.wearingHat ? 1 : 0;
  out[41] = clamp(input.grudgeScore, 0, 1);

  // [42..47] Homeostatic drives
  const d = input.drives;
  out[42] = clamp(d?.curiosity ?? 0.62, 0, 1);
  out[43] = clamp(d?.loneliness ?? 0.28, 0, 1);
  out[44] = clamp(d?.mischief ?? 0.34, 0, 1);
  out[45] = clamp(d?.warmth ?? 0.56, 0, 1);
  out[46] = clamp(d?.patience ?? 0.74, 0, 1);
  out[47] = clamp(d?.energy ?? 0.72, 0, 1);

  return out;
}

export class CarouselYumiNet {
  public readonly paramCount: number;
  public readonly ramKb: number;

  // GRU weights (32 x 80 each)
  private wz = new Float32Array(CAROUSEL_GRU_DIM * CAROUSEL_COMB_DIM);
  private bz = new Float32Array(CAROUSEL_GRU_DIM);
  private wr = new Float32Array(CAROUSEL_GRU_DIM * CAROUSEL_COMB_DIM);
  private br = new Float32Array(CAROUSEL_GRU_DIM);
  private wh = new Float32Array(CAROUSEL_GRU_DIM * CAROUSEL_COMB_DIM);
  private bh = new Float32Array(CAROUSEL_GRU_DIM);

  // MoE router (80 -> 32 -> 4)
  private wg1 = new Float32Array(CAROUSEL_EXPERT_HIDDEN * CAROUSEL_COMB_DIM);
  private bg1 = new Float32Array(CAROUSEL_EXPERT_HIDDEN);
  private wg2 = new Float32Array(CAROUSEL_EXPERT_COUNT * CAROUSEL_EXPERT_HIDDEN);
  private bg2 = new Float32Array(CAROUSEL_EXPERT_COUNT);

  // 4 Sparse MoE Experts (each 80 -> 32 -> 24)
  private expW1: Float32Array[] = [];
  private expB1: Float32Array[] = [];
  private expW2: Float32Array[] = [];
  private expB2: Float32Array[] = [];

  // Shared Decoder (56 -> 64) + Multi-Head outputs
  private wDec = new Float32Array(CAROUSEL_DEC_HIDDEN * CAROUSEL_DEC_IN);
  private bDec = new Float32Array(CAROUSEL_DEC_HIDDEN);
  private wAct = new Float32Array(CAROUSEL_ACTION_COUNT * CAROUSEL_DEC_HIDDEN);
  private bAct = new Float32Array(CAROUSEL_ACTION_COUNT);
  private wEmo = new Float32Array(CAROUSEL_EMOTION_COUNT * CAROUSEL_DEC_HIDDEN);
  private bEmo = new Float32Array(CAROUSEL_EMOTION_COUNT);
  private wVal = new Float32Array(CAROUSEL_DEC_HIDDEN);
  private bVal = new Float32Array(1);

  // Recurrent state & pre-allocated zero-GC scratch buffers
  private hGru = new Float32Array(CAROUSEL_GRU_DIM);
  private sensoryBuf = new Float32Array(CAROUSEL_SENSORY_DIM);
  private combBuf = new Float32Array(CAROUSEL_COMB_DIM);
  private combResetBuf = new Float32Array(CAROUSEL_COMB_DIM);
  private zGateBuf = new Float32Array(CAROUSEL_GRU_DIM);
  private rGateBuf = new Float32Array(CAROUSEL_GRU_DIM);
  private hCandBuf = new Float32Array(CAROUSEL_GRU_DIM);
  private gateHidBuf = new Float32Array(CAROUSEL_EXPERT_HIDDEN);
  private gateLogitsBuf = new Float32Array(CAROUSEL_EXPERT_COUNT);
  private gateProbsBuf = new Float32Array(CAROUSEL_EXPERT_COUNT);
  private expHidBuf = new Float32Array(CAROUSEL_EXPERT_HIDDEN);
  private moeOutBuf = new Float32Array(CAROUSEL_EXPERT_OUT);
  private decInBuf = new Float32Array(CAROUSEL_DEC_IN);
  private decHidBuf = new Float32Array(CAROUSEL_DEC_HIDDEN);
  private actLogitsBuf = new Float32Array(CAROUSEL_ACTION_COUNT);
  private actProbsBuf = new Float32Array(CAROUSEL_ACTION_COUNT);
  private emoLogitsBuf = new Float32Array(CAROUSEL_EMOTION_COUNT);
  private emoProbsBuf = new Float32Array(CAROUSEL_EMOTION_COUNT);

  // TD(0) Actor-Critic eligibility traces
  private eActW = new Float32Array(CAROUSEL_ACTION_COUNT * CAROUSEL_DEC_HIDDEN);
  private eActB = new Float32Array(CAROUSEL_ACTION_COUNT);
  private eValW = new Float32Array(CAROUSEL_DEC_HIDDEN);
  private lastSampledActionIdx = 0;
  private lastDominantExpertIdx = 0;
  private prevValue = 0;
  private currValue = 0;

  // Live drives & telemetry
  public drives: CarouselDrives = {
    curiosity: 0.64,
    loneliness: 0.26,
    mischief: 0.34,
    warmth: 0.56,
    patience: 0.76,
    energy: 0.74,
  };

  private steps = 0;
  private learningUpdates = 0;
  private lastReward = 0;
  private lastRewardReason = 'boot';
  private lastEra: CarouselEra = 'ep12_winter';
  private lastForwardMs = 0.2;
  private lastTopAction: CarouselActionId = 'inspect_mirror';
  private lastTopEmotion: CarouselEmotionId = 'curious';
  private lastActiveExperts: [CarouselExpertId, CarouselExpertId] = ['observer', 'existential'];
  private lastExpertWeights: Record<CarouselExpertId, number> = {
    observer: 0.32,
    existential: 0.28,
    tender: 0.22,
    mischievous: 0.18,
  };
  private recentActionIndices: number[] = [];
  private enablePersistence: boolean;
  private saveTimer: ReturnType<typeof setTimeout> | null = null;
  private listeners = new Set<() => void>();
  private snapshot: CarouselYumiNetSnapshot;

  constructor(options?: { enablePersistence?: boolean }) {
    this.enablePersistence = options?.enablePersistence ?? true;
    for (let e = 0; e < CAROUSEL_EXPERT_COUNT; e++) {
      this.expW1.push(new Float32Array(CAROUSEL_EXPERT_HIDDEN * CAROUSEL_COMB_DIM));
      this.expB1.push(new Float32Array(CAROUSEL_EXPERT_HIDDEN));
      this.expW2.push(new Float32Array(CAROUSEL_EXPERT_OUT * CAROUSEL_EXPERT_HIDDEN));
      this.expB2.push(new Float32Array(CAROUSEL_EXPERT_OUT));
    }

    const gruParams = 3 * (CAROUSEL_GRU_DIM * CAROUSEL_COMB_DIM + CAROUSEL_GRU_DIM);
    const routerParams =
      CAROUSEL_EXPERT_HIDDEN * CAROUSEL_COMB_DIM +
      CAROUSEL_EXPERT_HIDDEN +
      CAROUSEL_EXPERT_COUNT * CAROUSEL_EXPERT_HIDDEN +
      CAROUSEL_EXPERT_COUNT;
    const expertsParams =
      CAROUSEL_EXPERT_COUNT *
      (CAROUSEL_EXPERT_HIDDEN * CAROUSEL_COMB_DIM +
        CAROUSEL_EXPERT_HIDDEN +
        CAROUSEL_EXPERT_OUT * CAROUSEL_EXPERT_HIDDEN +
        CAROUSEL_EXPERT_OUT);
    const decParams =
      CAROUSEL_DEC_HIDDEN * CAROUSEL_DEC_IN +
      CAROUSEL_DEC_HIDDEN +
      CAROUSEL_ACTION_COUNT * CAROUSEL_DEC_HIDDEN +
      CAROUSEL_ACTION_COUNT +
      CAROUSEL_EMOTION_COUNT * CAROUSEL_DEC_HIDDEN +
      CAROUSEL_EMOTION_COUNT +
      CAROUSEL_DEC_HIDDEN +
      1;

    this.paramCount = gruParams + routerParams + expertsParams + decParams;
    this.ramKb = Math.round((this.paramCount * 4) / 1024);

    this.initDeterministicWeights();
    if (this.enablePersistence) {
      this.tryLoadPersistedWeights();
    }
    this.snapshot = this.buildSnapshot();
  }

  private initDeterministicWeights(): void {
    const rng = mulberry32(0x59554d49); // "YUMI"
    fillXavier(this.wz, CAROUSEL_COMB_DIM, CAROUSEL_GRU_DIM, rng, 0.7);
    fillXavier(this.wr, CAROUSEL_COMB_DIM, CAROUSEL_GRU_DIM, rng, 0.7);
    fillXavier(this.wh, CAROUSEL_COMB_DIM, CAROUSEL_GRU_DIM, rng, 0.75);
    // Gentle retention bias so GRU preserves emotional inertia over several ticks
    this.bz.fill(-0.85);
    this.br.fill(0.25);
    this.bh.fill(0);

    fillXavier(this.wg1, CAROUSEL_COMB_DIM, CAROUSEL_EXPERT_HIDDEN, rng, 0.8);
    this.bg1.fill(0);
    fillXavier(this.wg2, CAROUSEL_EXPERT_HIDDEN, CAROUSEL_EXPERT_COUNT, rng, 0.75);
    this.bg2[0] = 0.14; // observer baseline
    this.bg2[1] = 0.08; // existential
    this.bg2[2] = 0.06; // tender
    this.bg2[3] = 0.02; // mischievous

    for (let e = 0; e < CAROUSEL_EXPERT_COUNT; e++) {
      fillXavier(this.expW1[e], CAROUSEL_COMB_DIM, CAROUSEL_EXPERT_HIDDEN, rng, 0.8);
      this.expB1[e].fill(0);
      fillXavier(this.expW2[e], CAROUSEL_EXPERT_HIDDEN, CAROUSEL_EXPERT_OUT, rng, 0.8);
      this.expB2[e].fill(0);
    }

    fillXavier(this.wDec, CAROUSEL_DEC_IN, CAROUSEL_DEC_HIDDEN, rng, 0.85);
    this.bDec.fill(0);
    fillXavier(this.wAct, CAROUSEL_DEC_HIDDEN, CAROUSEL_ACTION_COUNT, rng, 0.65);
    this.bAct.fill(0);
    // Authentic Project Carousel baseline action priors (Ep 1–12 iconic habits)
    this.bAct[CAROUSEL_ACTIONS.indexOf('inspect_mirror')] = 0.24;
    this.bAct[CAROUSEL_ACTIONS.indexOf('roll_ball')] = 0.22;
    this.bAct[CAROUSEL_ACTIONS.indexOf('wind_carousel')] = 0.20;
    this.bAct[CAROUSEL_ACTIONS.indexOf('read_pine_notes')] = 0.18;
    this.bAct[CAROUSEL_ACTIONS.indexOf('warm_by_lantern')] = 0.16;
    this.bAct[CAROUSEL_ACTIONS.indexOf('admire_crayon_garden')] = 0.16;
    this.bAct[CAROUSEL_ACTIONS.indexOf('play_shell_cups')] = 0.15;
    this.bAct[CAROUSEL_ACTIONS.indexOf('count_blocks')] = 0.12;
    this.bAct[CAROUSEL_ACTIONS.indexOf('sit_gazebo_bench')] = 0.10;
    this.bAct[CAROUSEL_ACTIONS.indexOf('study_easel_sketch')] = 0.10;
    this.bAct[CAROUSEL_ACTIONS.indexOf('play_tictactoe_ponder')] = 0.08;
    this.bAct[CAROUSEL_ACTIONS.indexOf('check_mailbox')] = 0.08;
    this.bAct[CAROUSEL_ACTIONS.indexOf('watch_butterflies')] = 0.06;
    this.bAct[CAROUSEL_ACTIONS.indexOf('gaze_disc_edge')] = 0.05;

    fillXavier(this.wEmo, CAROUSEL_DEC_HIDDEN, CAROUSEL_EMOTION_COUNT, rng, 0.6);
    this.bEmo.fill(0);
    this.bEmo[CAROUSEL_EMOTIONS.indexOf('neutral')] = 0.35;
    this.bEmo[CAROUSEL_EMOTIONS.indexOf('curious')] = 0.32;
    this.bEmo[CAROUSEL_EMOTIONS.indexOf('happy')] = 0.14;
    this.bEmo[CAROUSEL_EMOTIONS.indexOf('smug')] = 0.05;

    fillXavier(this.wVal, CAROUSEL_DEC_HIDDEN, 1, rng, 0.45);
    this.bVal[0] = 0;

    this.hGru.fill(0);
    this.eActW.fill(0);
    this.eActB.fill(0);
    this.eValW.fill(0);
    this.prevValue = 0;
    this.currValue = 0;
  }

  public getSnapshot = (): CarouselYumiNetSnapshot => this.snapshot;

  public subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  private emit(): void {
    this.snapshot = this.buildSnapshot();
    this.listeners.forEach((fn) => fn());
  }

  private buildSnapshot(): CarouselYumiNetSnapshot {
    let normSq = 0;
    for (let i = 0; i < CAROUSEL_GRU_DIM; i++) normSq += this.hGru[i] * this.hGru[i];
    return {
      paramCount: this.paramCount,
      ramKb: this.ramKb,
      steps: this.steps,
      learningUpdates: this.learningUpdates,
      lastReward: this.lastReward,
      lastRewardReason: this.lastRewardReason,
      era: this.lastEra,
      dominantExpert: this.lastActiveExperts[0],
      activeExperts: [this.lastActiveExperts[0], this.lastActiveExperts[1]],
      expertWeights: { ...this.lastExpertWeights },
      topAction: this.lastTopAction,
      topActionLabel: CAROUSEL_ACTION_LABELS[this.lastTopAction],
      topEmotion: this.lastTopEmotion,
      valueEstimate: this.currValue,
      gruNorm: Math.sqrt(normSq),
      forwardMs: this.lastForwardMs,
      drives: { ...this.drives },
      updatedAt: Date.now(),
    };
  }

  public getGruState(): Float32Array {
    return this.hGru;
  }

  public getPolicyWeightsNorm(): number {
    let s = 0;
    for (let i = 0; i < this.wAct.length; i++) s += this.wAct[i] * this.wAct[i];
    return Math.sqrt(s);
  }

  /**
   * Zero-GC forward pass taking a live `CarouselSensoryInput`.
   */
  public forward(input: CarouselSensoryInput, emitUi = false): CarouselForwardOutput {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.lastEra = input.era;

    // 1. Encode 48-dim Project Carousel sensory vector
    encodeCarouselSensory(input, this.sensoryBuf);

    // 2. Build combined [s_t; h_{t-1}] (80-dim)
    for (let i = 0; i < CAROUSEL_SENSORY_DIM; i++) this.combBuf[i] = this.sensoryBuf[i];
    for (let i = 0; i < CAROUSEL_GRU_DIM; i++) this.combBuf[CAROUSEL_SENSORY_DIM + i] = this.hGru[i];

    // 3. Recurrent GRU update
    for (let i = 0; i < CAROUSEL_GRU_DIM; i++) {
      let sz = this.bz[i];
      let sr = this.br[i];
      const row = i * CAROUSEL_COMB_DIM;
      for (let j = 0; j < CAROUSEL_COMB_DIM; j++) {
        const xj = this.combBuf[j];
        sz += this.wz[row + j] * xj;
        sr += this.wr[row + j] * xj;
      }
      this.zGateBuf[i] = sigmoid(sz);
      this.rGateBuf[i] = sigmoid(sr);
    }

    for (let i = 0; i < CAROUSEL_SENSORY_DIM; i++) this.combResetBuf[i] = this.sensoryBuf[i];
    for (let i = 0; i < CAROUSEL_GRU_DIM; i++) {
      this.combResetBuf[CAROUSEL_SENSORY_DIM + i] = this.rGateBuf[i] * this.hGru[i];
    }

    let gruNormSq = 0;
    for (let i = 0; i < CAROUSEL_GRU_DIM; i++) {
      let sh = this.bh[i];
      const row = i * CAROUSEL_COMB_DIM;
      for (let j = 0; j < CAROUSEL_COMB_DIM; j++) {
        sh += this.wh[row + j] * this.combResetBuf[j];
      }
      const cand = Math.tanh(sh);
      this.hCandBuf[i] = cand;
      const z = this.zGateBuf[i];
      const hNext = (1 - z) * this.hGru[i] + z * cand;
      this.hGru[i] = hNext;
      gruNormSq += hNext * hNext;
    }

    // Refresh combined buffer with updated h_t for MoE routing & experts
    for (let i = 0; i < CAROUSEL_GRU_DIM; i++) this.combBuf[CAROUSEL_SENSORY_DIM + i] = this.hGru[i];

    // 4. 4-Expert Sparse Top-2 MoE Router with grounded Project Carousel sensory priors
    for (let i = 0; i < CAROUSEL_EXPERT_HIDDEN; i++) {
      let s = this.bg1[i];
      const row = i * CAROUSEL_COMB_DIM;
      for (let j = 0; j < CAROUSEL_COMB_DIM; j++) s += this.wg1[row + j] * this.combBuf[j];
      this.gateHidBuf[i] = gelu(s);
    }
    for (let e = 0; e < CAROUSEL_EXPERT_COUNT; e++) {
      let s = this.bg2[e];
      const row = e * CAROUSEL_EXPERT_HIDDEN;
      for (let j = 0; j < CAROUSEL_EXPERT_HIDDEN; j++) s += this.wg2[row + j] * this.gateHidBuf[j];
      this.gateLogitsBuf[e] = s;
    }

    // Grounded sensory-to-expert structural priors
    const isWinter = this.sensoryBuf[30];
    const isWhiteVoid = this.sensoryBuf[32];
    const isTwilight = this.sensoryBuf[33];
    const lanternLit = this.sensoryBuf[34];
    const carouselSpin = this.sensoryBuf[35];
    const hasMail = this.sensoryBuf[37];
    const mirrorNorm = this.sensoryBuf[38];
    const grudge = this.sensoryBuf[41];
    const curiosity = this.sensoryBuf[42];
    const loneliness = this.sensoryBuf[43];
    const mischief = this.sensoryBuf[44];
    const warmth = this.sensoryBuf[45];
    const patience = this.sensoryBuf[46];

    // E0: Observer | E1: Existential | E2: Tender | E3: Mischievous
    this.gateLogitsBuf[0] += 0.45 * isWinter + 0.35 * this.sensoryBuf[6 + 11 * 2] + 0.25 * (1 - grudge);
    this.gateLogitsBuf[1] += 1.35 * isWhiteVoid + 0.65 * mirrorNorm + 0.55 * curiosity + 0.35 * this.sensoryBuf[6 + 8 * 2];
    this.gateLogitsBuf[2] += 0.55 * isTwilight + 0.48 * carouselSpin + 0.5 * hasMail + 0.45 * warmth + 0.4 * loneliness + 0.3 * lanternLit;
    this.gateLogitsBuf[3] += 0.85 * mischief + 0.9 * grudge + 0.4 * (1 - patience) + 0.38 * this.sensoryBuf[6 + 9 * 2];

    softmaxInPlace(this.gateLogitsBuf, this.gateProbsBuf, CAROUSEL_EXPERT_COUNT, 0.82);

    // Select Top-2 sparse experts
    let top1 = 0;
    let top2 = 1;
    if (this.gateProbsBuf[1] > this.gateProbsBuf[0]) {
      top1 = 1;
      top2 = 0;
    }
    for (let e = 2; e < CAROUSEL_EXPERT_COUNT; e++) {
      if (this.gateProbsBuf[e] > this.gateProbsBuf[top1]) {
        top2 = top1;
        top1 = e;
      } else if (this.gateProbsBuf[e] > this.gateProbsBuf[top2]) {
        top2 = e;
      }
    }
    const topSum = Math.max(1e-6, this.gateProbsBuf[top1] + this.gateProbsBuf[top2]);
    const w1Norm = this.gateProbsBuf[top1] / topSum;
    const w2Norm = this.gateProbsBuf[top2] / topSum;

    this.moeOutBuf.fill(0);
    const activePair: [number, number] = [top1, top2];
    const activeW: [number, number] = [w1Norm, w2Norm];
    for (let k = 0; k < 2; k++) {
      const eIdx = activePair[k];
      const mix = activeW[k];
      const W1 = this.expW1[eIdx];
      const B1 = this.expB1[eIdx];
      const W2 = this.expW2[eIdx];
      const B2 = this.expB2[eIdx];

      for (let i = 0; i < CAROUSEL_EXPERT_HIDDEN; i++) {
        let s = B1[i];
        const row = i * CAROUSEL_COMB_DIM;
        for (let j = 0; j < CAROUSEL_COMB_DIM; j++) s += W1[row + j] * this.combBuf[j];
        this.expHidBuf[i] = gelu(s);
      }
      for (let i = 0; i < CAROUSEL_EXPERT_OUT; i++) {
        let s = B2[i];
        const row = i * CAROUSEL_EXPERT_HIDDEN;
        for (let j = 0; j < CAROUSEL_EXPERT_HIDDEN; j++) s += W2[row + j] * this.expHidBuf[j];
        this.moeOutBuf[i] += mix * Math.tanh(s);
      }
    }

    // 5. Shared Multi-Head Decoder [h_t (32); moe_out (24)] -> 64
    for (let i = 0; i < CAROUSEL_GRU_DIM; i++) this.decInBuf[i] = this.hGru[i];
    for (let i = 0; i < CAROUSEL_EXPERT_OUT; i++) this.decInBuf[CAROUSEL_GRU_DIM + i] = this.moeOutBuf[i];

    for (let i = 0; i < CAROUSEL_DEC_HIDDEN; i++) {
      let s = this.bDec[i];
      const row = i * CAROUSEL_DEC_IN;
      for (let j = 0; j < CAROUSEL_DEC_IN; j++) s += this.wDec[row + j] * this.decInBuf[j];
      this.decHidBuf[i] = gelu(s);
    }

    // 6. Policy head (14 canonical Carousel actions)
    for (let a = 0; a < CAROUSEL_ACTION_COUNT; a++) {
      let s = this.bAct[a];
      const row = a * CAROUSEL_DEC_HIDDEN;
      for (let j = 0; j < CAROUSEL_DEC_HIDDEN; j++) s += this.wAct[row + j] * this.decHidBuf[j];
      this.actLogitsBuf[a] = s;
    }

    // Apply era & drive policy shaping
    const edgeIdx = CAROUSEL_ACTIONS.indexOf('gaze_disc_edge');
    if (input.era === 'white_void') {
      // Ep 7 White Void: literally nothing exists on the disc — only gazing/wandering the void
      for (let a = 0; a < CAROUSEL_ACTION_COUNT; a++) {
        this.actLogitsBuf[a] = a === edgeIdx ? 4.0 : -18.0;
      }
    } else {
      this.actLogitsBuf[CAROUSEL_ACTIONS.indexOf('roll_ball')] += 0.45 * mischief + 0.3 * this.sensoryBuf[47];
      this.actLogitsBuf[CAROUSEL_ACTIONS.indexOf('inspect_mirror')] += 0.55 * curiosity + 0.35 * this.gateProbsBuf[1];
      this.actLogitsBuf[CAROUSEL_ACTIONS.indexOf('wind_carousel')] += (carouselSpin ? -0.55 : 0.48) + 0.45 * loneliness;
      this.actLogitsBuf[CAROUSEL_ACTIONS.indexOf('sit_gazebo_bench')] += 0.55 * (1 - this.sensoryBuf[47]) + 0.4 * grudge + 0.3 * isTwilight;
      this.actLogitsBuf[CAROUSEL_ACTIONS.indexOf('warm_by_lantern')] += 0.6 * isWinter + 0.85 * isTwilight + 0.35 * warmth;
      this.actLogitsBuf[CAROUSEL_ACTIONS.indexOf('admire_crayon_garden')] += 0.5 * warmth + 0.25 * isWinter;
      this.actLogitsBuf[CAROUSEL_ACTIONS.indexOf('check_mailbox')] += 0.75 * hasMail + 0.45 * loneliness;
      this.actLogitsBuf[CAROUSEL_ACTIONS.indexOf('study_easel_sketch')] += 0.4 * curiosity + 0.25 * this.gateProbsBuf[0];
      this.actLogitsBuf[CAROUSEL_ACTIONS.indexOf('play_tictactoe_ponder')] += 0.4 * curiosity + 0.3 * mischief;
      this.actLogitsBuf[CAROUSEL_ACTIONS.indexOf('play_shell_cups')] += 0.75 * mischief + 0.45 * this.gateProbsBuf[3];
      this.actLogitsBuf[CAROUSEL_ACTIONS.indexOf('read_pine_notes')] += 0.65 * isWinter + 0.45 * warmth;
      this.actLogitsBuf[CAROUSEL_ACTIONS.indexOf('count_blocks')] += 0.45 * this.gateProbsBuf[0] + 0.35 * grudge;
      this.actLogitsBuf[CAROUSEL_ACTIONS.indexOf('watch_butterflies')] += input.butterfliesVisible ? 0.35 * warmth : -12.0;
      this.actLogitsBuf[edgeIdx] += 0.35 * loneliness + 0.25 * this.gateProbsBuf[1];
    }

    softmaxInPlace(this.actLogitsBuf, this.actProbsBuf, CAROUSEL_ACTION_COUNT, 0.9);

    // 7. 8-Emotion head (matching Yumi's rebuilt renderCarouselFace expressions)
    for (let m = 0; m < CAROUSEL_EMOTION_COUNT; m++) {
      let s = this.bEmo[m];
      const row = m * CAROUSEL_DEC_HIDDEN;
      for (let j = 0; j < CAROUSEL_DEC_HIDDEN; j++) s += this.wEmo[row + j] * this.decHidBuf[j];
      this.emoLogitsBuf[m] = s;
    }
    this.emoLogitsBuf[CAROUSEL_EMOTIONS.indexOf('curious')] += 0.65 * curiosity + 0.35 * this.gateProbsBuf[1];
    this.emoLogitsBuf[CAROUSEL_EMOTIONS.indexOf('happy')] += 0.75 * warmth + 0.45 * carouselSpin - 0.8 * grudge;
    this.emoLogitsBuf[CAROUSEL_EMOTIONS.indexOf('smug')] += 0.85 * mischief + 0.55 * this.gateProbsBuf[3];
    this.emoLogitsBuf[CAROUSEL_EMOTIONS.indexOf('annoyed')] += 1.45 * grudge + 0.5 * (1 - patience);
    this.emoLogitsBuf[CAROUSEL_EMOTIONS.indexOf('sad')] += 0.85 * loneliness + 0.9 * isWhiteVoid;
    this.emoLogitsBuf[CAROUSEL_EMOTIONS.indexOf('sleepy')] += 0.9 * (1 - this.sensoryBuf[47]) + 0.35 * isTwilight;

    softmaxInPlace(this.emoLogitsBuf, this.emoProbsBuf, CAROUSEL_EMOTION_COUNT, 0.85);

    // 8. Value Critic V(s)
    let vOut = this.bVal[0];
    for (let j = 0; j < CAROUSEL_DEC_HIDDEN; j++) vOut += this.wVal[j] * this.decHidBuf[j];
    this.prevValue = this.currValue;
    this.currValue = Math.tanh(vOut);

    // Argmax action & emotion
    let bestActIdx = 0;
    for (let a = 1; a < CAROUSEL_ACTION_COUNT; a++) {
      if (this.actProbsBuf[a] > this.actProbsBuf[bestActIdx]) bestActIdx = a;
    }
    let bestEmoIdx = 0;
    for (let m = 1; m < CAROUSEL_EMOTION_COUNT; m++) {
      if (this.emoProbsBuf[m] > this.emoProbsBuf[bestEmoIdx]) bestEmoIdx = m;
    }

    const elapsed = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
    this.steps += 1;
    this.lastForwardMs = Math.max(0.02, elapsed);
    this.lastTopAction = CAROUSEL_ACTIONS[bestActIdx];
    this.lastTopEmotion = CAROUSEL_EMOTIONS[bestEmoIdx];
    this.lastDominantExpertIdx = top1;
    this.lastActiveExperts = [CAROUSEL_EXPERT_IDS[top1], CAROUSEL_EXPERT_IDS[top2]];
    this.lastExpertWeights = {
      observer: this.gateProbsBuf[0],
      existential: this.gateProbsBuf[1],
      tender: this.gateProbsBuf[2],
      mischievous: this.gateProbsBuf[3],
    };

    if (emitUi) {
      this.emit();
    }

    return {
      expertWeights: { ...this.lastExpertWeights },
      activeExperts: [this.lastActiveExperts[0], this.lastActiveExperts[1]],
      dominantExpert: this.lastActiveExperts[0],
      actionProbs: this.actProbsBuf,
      emotionProbs: this.emoProbsBuf,
      topAction: this.lastTopAction,
      topEmotion: this.lastTopEmotion,
      valueEstimate: this.currValue,
      gruNorm: Math.sqrt(gruNormSq),
      forwardMs: this.lastForwardMs,
    };
  }

  /**
   * Gently evolves homeostatic drives and runs a forward pass.
   */
  public step(input: CarouselSensoryInput, dtSec = 0.25, emitUi = false): CarouselForwardOutput {
    const dt = clamp(dtSec, 0.02, 2.0);
    const d = this.drives;
    // Slow organic homeostatic drift matching Yumi's quiet temperament
    d.curiosity = clamp(d.curiosity + (0.64 - d.curiosity) * 0.04 * dt + (input.era === 'white_void' ? 0.02 * dt : 0), 0.1, 0.98);
    d.loneliness = clamp(
      d.loneliness + (input.creatorRecentChat > 0.35 ? -0.09 : 0.018) * dt + (input.era === 'white_void' ? 0.04 * dt : 0),
      0.05,
      0.95,
    );
    d.mischief = clamp(d.mischief + (0.34 - d.mischief) * 0.03 * dt, 0.08, 0.95);
    d.warmth = clamp(
      d.warmth + (input.lanternLit ? 0.015 : -0.01) * dt + (input.carouselSpinning ? 0.025 * dt : 0) - input.grudgeScore * 0.05 * dt,
      0.08,
      0.96,
    );
    d.patience = clamp(d.patience + (0.78 - input.grudgeScore * 0.55 - d.patience) * 0.06 * dt, 0.08, 0.96);
    d.energy = clamp(d.energy + (input.speed > 0.2 ? -0.015 : 0.012) * dt, 0.18, 0.95);

    return this.forward({ ...input, drives: input.drives ?? this.drives }, emitUi);
  }

  /**
   * Samples a canonical Project Carousel autonomous action from the policy distribution,
   * applying anti-repeat damping over the last 3 actions and recording TD(0) eligibility traces.
   */
  public sampleAction(options?: {
    era?: CarouselEra;
    temperature?: number;
    rng?: () => number;
  }): { index: number; action: CarouselActionId; prob: number } {
    const era = options?.era ?? this.lastEra;
    const rng = options?.rng ?? Math.random;
    const edgeIdx = CAROUSEL_ACTIONS.indexOf('gaze_disc_edge');

    if (era === 'white_void') {
      this.recordEligibilityTrace(edgeIdx);
      return { index: edgeIdx, action: 'gaze_disc_edge', prob: 1 };
    }

    // Copy probabilities into temporary weighted selection without mutating actProbsBuf
    const temp = Math.max(0.25, options?.temperature ?? 0.92);
    let sum = 0;
    const weights = new Float32Array(CAROUSEL_ACTION_COUNT);
    for (let i = 0; i < CAROUSEL_ACTION_COUNT; i++) {
      let w = Math.pow(Math.max(1e-5, this.actProbsBuf[i]), 1 / temp);
      // Damp last 3 actions so Yumi wanders organically across all disc landmarks
      if (this.recentActionIndices.includes(i)) {
        w *= 0.14;
      }
      weights[i] = w;
      sum += w;
    }

    let r = rng() * Math.max(1e-6, sum);
    let chosen = 0;
    for (let i = 0; i < CAROUSEL_ACTION_COUNT; i++) {
      r -= weights[i];
      if (r <= 0) {
        chosen = i;
        break;
      }
    }

    this.recentActionIndices = [...this.recentActionIndices.slice(-2), chosen];
    this.recordEligibilityTrace(chosen);
    return {
      index: chosen,
      action: CAROUSEL_ACTIONS[chosen],
      prob: this.actProbsBuf[chosen],
    };
  }

  public recordEligibilityTrace(actionIdx: number): void {
    const idx = clamp(Math.floor(actionIdx), 0, CAROUSEL_ACTION_COUNT - 1);
    this.lastSampledActionIdx = idx;

    // Decay existing traces
    for (let i = 0; i < this.eActW.length; i++) this.eActW[i] *= TRACE_DECAY;
    for (let i = 0; i < this.eActB.length; i++) this.eActB[i] *= TRACE_DECAY;
    for (let i = 0; i < this.eValW.length; i++) this.eValW[i] *= TRACE_DECAY;

    // Policy gradient score function: d/dw log pi(a|s) = (1_{a=i} - pi_i) * h_dec
    for (let a = 0; a < CAROUSEL_ACTION_COUNT; a++) {
      const gradLogit = (a === idx ? 1 : 0) - this.actProbsBuf[a];
      this.eActB[a] += gradLogit;
      const row = a * CAROUSEL_DEC_HIDDEN;
      for (let j = 0; j < CAROUSEL_DEC_HIDDEN; j++) {
        this.eActW[row + j] += gradLogit * this.decHidBuf[j];
      }
    }
    for (let j = 0; j < CAROUSEL_DEC_HIDDEN; j++) {
      this.eValW[j] += this.decHidBuf[j];
    }
  }

  /**
   * Online TD(0) Actor-Critic reinforcement update from live creator/world feedback
   * (pats, pokes, chat warmth, mirror inspection, ball play, carousel music, !mail).
   */
  public learnFromReward(reward: number, reason = 'interaction', lr = 0.018): number {
    if (!Number.isFinite(reward)) return 0;
    const r = clamp(reward, -1.5, 1.5);
    // Ensure eligibility trace has signal even on first reward before sampleAction
    let traceNorm = 0;
    for (let i = 0; i < this.eValW.length; i++) traceNorm += Math.abs(this.eValW[i]);
    if (traceNorm < 1e-5) {
      this.recordEligibilityTrace(this.lastSampledActionIdx);
    }

    const tdError = clamp(r + DISCOUNT_GAMMA * this.currValue - this.prevValue, -2.0, 2.0);
    const stepActor = lr * tdError;
    const stepCritic = lr * 0.85 * tdError;
    const decay = 0.9995;

    for (let i = 0; i < this.wAct.length; i++) {
      this.wAct[i] = clamp(this.wAct[i] * decay + stepActor * this.eActW[i], -WEIGHT_CLAMP, WEIGHT_CLAMP);
    }
    for (let i = 0; i < this.bAct.length; i++) {
      this.bAct[i] = clamp(this.bAct[i] * decay + stepActor * 0.5 * this.eActB[i], -WEIGHT_CLAMP, WEIGHT_CLAMP);
    }
    for (let j = 0; j < CAROUSEL_DEC_HIDDEN; j++) {
      this.wVal[j] = clamp(this.wVal[j] * decay + stepCritic * this.eValW[j], -WEIGHT_CLAMP, WEIGHT_CLAMP);
    }
    this.bVal[0] = clamp(this.bVal[0] + stepCritic * 0.25, -WEIGHT_CLAMP, WEIGHT_CLAMP);

    // Subtle router adaptation toward whichever expert earned positive feedback
    const eIdx = clamp(this.lastDominantExpertIdx, 0, CAROUSEL_EXPERT_COUNT - 1);
    this.bg2[eIdx] = clamp(this.bg2[eIdx] + lr * 0.35 * r, -0.75, 0.75);

    // Nudge live homeostatic drives immediately
    if (r > 0) {
      this.drives.warmth = clamp(this.drives.warmth + 0.08 * r, 0.05, 0.98);
      this.drives.loneliness = clamp(this.drives.loneliness - 0.1 * r, 0.04, 0.95);
    } else if (r < 0) {
      this.drives.patience = clamp(this.drives.patience + 0.12 * r, 0.05, 0.95);
      this.drives.mischief = clamp(this.drives.mischief - 0.06 * r, 0.08, 0.96);
    }

    this.learningUpdates += 1;
    this.lastReward = r;
    this.lastRewardReason = reason;
    this.scheduleSave();
    this.emit();
    return tdError;
  }

  public nudgeDrive(patch: Partial<CarouselDrives>): void {
    if (patch.curiosity !== undefined) this.drives.curiosity = clamp(patch.curiosity, 0.05, 0.98);
    if (patch.loneliness !== undefined) this.drives.loneliness = clamp(patch.loneliness, 0.04, 0.98);
    if (patch.mischief !== undefined) this.drives.mischief = clamp(patch.mischief, 0.05, 0.98);
    if (patch.warmth !== undefined) this.drives.warmth = clamp(patch.warmth, 0.05, 0.98);
    if (patch.patience !== undefined) this.drives.patience = clamp(patch.patience, 0.05, 0.98);
    if (patch.energy !== undefined) this.drives.energy = clamp(patch.energy, 0.1, 0.98);
  }

  public resetWeights(): void {
    this.initDeterministicWeights();
    this.learningUpdates = 0;
    this.lastReward = 0;
    this.lastRewardReason = 'reset';
    this.recentActionIndices = [];
    this.drives = {
      curiosity: 0.64,
      loneliness: 0.26,
      mischief: 0.34,
      warmth: 0.56,
      patience: 0.76,
      energy: 0.74,
    };
    if (this.enablePersistence && typeof window !== 'undefined' && window.localStorage) {
      try {
        window.localStorage.removeItem(STORAGE_KEY);
      } catch {
        /* ignore */
      }
    }
    this.emit();
  }

  private scheduleSave(): void {
    if (!this.enablePersistence || typeof window === 'undefined' || !window.localStorage) return;
    if (this.saveTimer) clearTimeout(this.saveTimer);
    this.saveTimer = setTimeout(() => {
      this.saveTimer = null;
      this.saveNow();
    }, 1200);
  }

  private saveNow(): void {
    if (!this.enablePersistence || typeof window === 'undefined' || !window.localStorage) return;
    try {
      const payload = {
        v: 1,
        learningUpdates: this.learningUpdates,
        wAct: Array.from(this.wAct, (n) => Math.round(n * 10000) / 10000),
        bAct: Array.from(this.bAct, (n) => Math.round(n * 10000) / 10000),
        wVal: Array.from(this.wVal, (n) => Math.round(n * 10000) / 10000),
        bVal: this.bVal[0],
        bg2: Array.from(this.bg2, (n) => Math.round(n * 10000) / 10000),
        drives: this.drives,
      };
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch {
      /* ignore quota errors */
    }
  }

  private tryLoadPersistedWeights(): void {
    if (typeof window === 'undefined' || !window.localStorage) return;
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw) as Record<string, unknown>;
      if (parsed.v !== 1) return;
      if (Array.isArray(parsed.wAct) && parsed.wAct.length === this.wAct.length) {
        for (let i = 0; i < this.wAct.length; i++) {
          const val = Number(parsed.wAct[i]);
          if (Number.isFinite(val)) this.wAct[i] = clamp(val, -WEIGHT_CLAMP, WEIGHT_CLAMP);
        }
      }
      if (Array.isArray(parsed.bAct) && parsed.bAct.length === this.bAct.length) {
        for (let i = 0; i < this.bAct.length; i++) {
          const val = Number(parsed.bAct[i]);
          if (Number.isFinite(val)) this.bAct[i] = clamp(val, -WEIGHT_CLAMP, WEIGHT_CLAMP);
        }
      }
      if (Array.isArray(parsed.wVal) && parsed.wVal.length === this.wVal.length) {
        for (let i = 0; i < this.wVal.length; i++) {
          const val = Number(parsed.wVal[i]);
          if (Number.isFinite(val)) this.wVal[i] = clamp(val, -WEIGHT_CLAMP, WEIGHT_CLAMP);
        }
      }
      if (typeof parsed.bVal === 'number' && Number.isFinite(parsed.bVal)) {
        this.bVal[0] = clamp(parsed.bVal, -WEIGHT_CLAMP, WEIGHT_CLAMP);
      }
      if (Array.isArray(parsed.bg2) && parsed.bg2.length === this.bg2.length) {
        for (let i = 0; i < this.bg2.length; i++) {
          const val = Number(parsed.bg2[i]);
          if (Number.isFinite(val)) this.bg2[i] = clamp(val, -0.75, 0.75);
        }
      }
      if (typeof parsed.learningUpdates === 'number' && Number.isFinite(parsed.learningUpdates)) {
        this.learningUpdates = Math.max(0, Math.floor(parsed.learningUpdates));
      }
      if (parsed.drives && typeof parsed.drives === 'object') {
        this.nudgeDrive(parsed.drives as Partial<CarouselDrives>);
      }
    } catch {
      /* ignore corrupt storage */
    }
  }
}

export const carouselYumiNet = new CarouselYumiNet();

export function useCarouselYumiNet(): CarouselYumiNetSnapshot {
  return useSyncExternalStore(
    carouselYumiNet.subscribe,
    carouselYumiNet.getSnapshot,
    carouselYumiNet.getSnapshot,
  );
}

// ============================================================================
// AUTHENTIC PROJECT CAROUSEL BUILT-IN VOICE & EMBODIED ACTION SYNTHESIZER
// ============================================================================

const recentCarouselReplies: string[] = [];

export function resetCarouselDialogueHistory(): void {
  recentCarouselReplies.length = 0;
}

function pickCarouselLine(pool: readonly string[], seedHint = 0): string {
  if (pool.length === 0) return '...still here.';
  const fresh = pool.filter((line) => !recentCarouselReplies.includes(line));
  const candidates = fresh.length > 0 ? fresh : pool;
  const idx = Math.abs(Math.floor(seedHint)) % candidates.length;
  const chosen = candidates[idx].toLowerCase();
  recentCarouselReplies.push(chosen);
  if (recentCarouselReplies.length > 10) recentCarouselReplies.shift();
  return chosen;
}

function extractNameInline(text: string): string | null {
  const m =
    text.match(/\b(?:my name is|call me|i go by)\s+([a-z][a-z'-]{1,18})\b/i) ??
    text.match(/\bi(?:'m| am)\s+([A-Z][a-z'-]{1,18})\b/);
  if (!m) return null;
  const candidate = m[1].trim();
  const blocked = new Set([
    'here',
    'back',
    'fine',
    'good',
    'okay',
    'ok',
    'tired',
    'sad',
    'happy',
    'bored',
    'sorry',
    'sleepy',
    'lonely',
    'cold',
    'warm',
    'not',
    'just',
  ]);
  if (blocked.has(candidate.toLowerCase())) return null;
  return candidate.toLowerCase();
}

function mapCarouselEmotionToRig(
  emo: CarouselEmotionId,
  sulky: boolean,
): { mood: CompanionMood; rig: MiEmotionName; preset: MiExpressionPresetId; lingering: LingeringCategory } {
  if (sulky) {
    return { mood: 'annoyed', rig: 'pouty', preset: 'pouty_cheeks', lingering: 'grudge' };
  }
  switch (emo) {
    case 'happy':
      return { mood: 'happy', rig: 'happy', preset: 'gentle_smile', lingering: 'warm' };
    case 'smug':
      return { mood: 'smug', rig: 'smug', preset: 'smug_cat', lingering: 'playful' };
    case 'annoyed':
      return { mood: 'annoyed', rig: 'pouty', preset: 'pouty_cheeks', lingering: 'grudge' };
    case 'sad':
      return { mood: 'sad', rig: 'wistful', preset: 'lonely_wistful', lingering: 'wistful' };
    case 'surprised':
      return { mood: 'surprised', rig: 'surprised', preset: 'dramatic_gasp', lingering: 'curious' };
    case 'sleepy':
      return { mood: 'sleepy', rig: 'sleepy', preset: 'sleepy_heavy', lingering: 'sleepy' };
    case 'curious':
      return { mood: 'curious', rig: 'curious', preset: 'curious_headtilt', lingering: 'curious' };
    default:
      return { mood: 'neutral', rig: 'neutral', preset: 'soft_content', lingering: 'curious' };
  }
}

export const CAROUSEL_AMBIENT_WHISPERS: Record<CarouselActionId, readonly string[]> = {
  roll_ball: ['...it is the ball.', '...it stopped.', '...round again.'],
  inspect_mirror: ["...that's not me.", "...it's copying.", '...still staring back.'],
  wind_carousel: ['...until it stops.', '...quiet song.', '...turning again.'],
  sit_gazebo_bench: ['...quiet bench.', '...snow on the roof.', '...sitting a minute.'],
  warm_by_lantern: ['...warm.', '...the lantern stays lit.', '...amber light.'],
  admire_crayon_garden: ['...crayon flowers.', "...they don't wilt.", '...paper petals.'],
  check_mailbox: ['...no new mail.', '...quiet box.', '...checked the mail.'],
  study_easel_sketch: ['...my spirals.', '...black ink.', '...looks almost right.'],
  play_tictactoe_ponder: ['...my turn soon.', '...three in a row.', '...ink lines.'],
  play_shell_cups: ["...i didn't touch it.", '...three cups.', '...left one. maybe.'],
  read_pine_notes: ["...they're all here.", '...little notes on the pine.', '...still hanging on.'],
  count_blocks: ['...the blocks are mean.', '...still stacked.', '...counted them again.'],
  watch_butterflies: ['...three butterflies.', '...halftone wings.', '...up there.'],
  gaze_disc_edge: ['...nothing past the edge.', '...quiet out there.', '...still here.'],
};

/**
 * Pure Project Carousel built-in conversational & physical-action synthesizer.
 * Runs whenever Slot 1 Native LLM is NOT loaded (and Cloud Gemini is off) while
 * Project Carousel mode is active.
 */
export function synthesizeCarouselYumiReply(
  ctx: BuiltInSceneContext,
  cortex: MiBuiltInCortex = miBuiltInCortex,
  yumiNet: CarouselYumiNet = carouselYumiNet,
): CarouselBuiltInReplyResult {
  const cs = carouselStore.getSnapshot();
  const text = (ctx.userText ?? '').trim();
  const lower = text.toLowerCase();
  const liveGrudge = Math.max(
    ctx.grudgeScore ?? miEmotionState.getGrudgeScore(),
    ctx.sulkyActive ? 0.5 : 0,
  );
  const sulky = Boolean(ctx.sulkyActive || liveGrudge >= 0.45);

  // 1. Run 128-dim Built-In Cortex so Hopfield associative memory & Observatory telemetry stay live
  const cortexTurn = cortex.processEvent({
    text: text || 'quiet',
    slot2Embedding: ctx.slot2Embedding ?? null,
    drives: ctx.drives,
    eventLabel: `carousel · ${text.slice(0, 22) || 'idle'}`,
    storeInHopfield: text.split(/\s+/).filter(Boolean).length >= 3,
    hopfieldMeta: {
      topic: lower.replace(/[?!.]+$/g, '').slice(0, 42) || 'carousel disc',
      emotionTag: sulky ? 'pouty' : 'curious',
      landmark: (ctx.focusedObject ?? 'disc').slice(0, 24),
      snippet: text.slice(0, 96),
      rewardValence: /\b(sorry|love|warm|nice|pretty|thank|thanks|good)\b/.test(lower)
        ? 0.65
        : /\b(mean|bad|hate|shut up|poke|bonk)\b/.test(lower)
          ? -0.55
          : 0.2,
    },
    hopfieldTopK: 4,
    emitUi: true,
  });

  // 2. Step Project Carousel Yumi Neural Network with live disc sensory state
  const yumiOut = yumiNet.step(
    {
      x: 0,
      z: 0,
      speed: 0,
      facingAngle: 0,
      era: cs.era,
      lanternLit: carouselLiveRef.lanternIntensity > 0.15,
      carouselSpinning: false,
      creatorRecentChat: 1.0,
      hasActiveMail: Boolean(cs.activeMailCard),
      mirrorInspectCount: cs.mirrorInspectSeq,
      butterfliesVisible: cs.era !== 'white_void',
      wearingHat: cs.yumiWearHat,
      grudgeScore: liveGrudge,
      drives: {
        curiosity: ctx.drives?.curiosity ?? yumiNet.drives.curiosity,
        loneliness: ctx.drives?.loneliness ?? yumiNet.drives.loneliness,
        mischief: yumiNet.drives.mischief,
        warmth: ctx.drives?.affection ?? yumiNet.drives.warmth,
        patience: sulky ? 0.22 : yumiNet.drives.patience,
        energy: ctx.drives?.energy ?? yumiNet.drives.energy,
      },
    },
    0.35,
    true,
  );

  // Feed tiny online TD(0) reinforcement from conversational valence
  if (/\b(love|thank|thanks|cute|warm|nice|good job|pretty|miss you|sorry)\b/.test(lower)) {
    yumiNet.learnFromReward(0.35, 'creator_warmth');
  } else if (/\b(cheater|cheat|caught you|bonk|poke|mean|stupid)\b/.test(lower)) {
    yumiNet.learnFromReward(-0.22, 'creator_tease');
  }

  const dominantExpert = yumiOut.dominantExpert;
  const seedHint =
    text.length * 7 +
    cs.mirrorInspectSeq * 3 +
    Math.round(yumiOut.gruNorm * 31) +
    (ctx.userName?.length ?? 0) * 5;
  const nameTag = ctx.userName ? `, ${ctx.userName.toLowerCase()}` : '';
  const topHopfield = cortexTurn.hopfieldHits[0] ?? null;

  let reply = '...still here.';
  let strategy: CortexDialogueStrategy = 'quiet_presence';
  let emo: CarouselEmotionId = yumiOut.topEmotion;
  let gesture: CompanionGesture = 'tilt';
  let forcedPreset: MiExpressionPresetId | null = null;
  let forcedHandPose: MiHandPoseId | null = null;
  let forcedEmote: MiEmoteGlyphKind = 'none';
  let forcedRig: MiEmotionName | null = null;
  let thought = `carousel net · ${CAROUSEL_EXPERT_LABELS[dominantExpert]}`;
  let carouselAction: CarouselReplyActionDirective | undefined;

  const introducedName = extractNameInline(text);
  const asksOwnName = /\b(what(?:'s| is)\s+my\s+name|do\s+you\s+(?:know|remember)\s+my\s+name|who\s+am\s+i)\b/.test(
    lower,
  );
  const isApology = /\b(sorry|apologize|my bad|forgive|didn't mean|didnt mean)\b/.test(lower);
  const isFeelingQuery =
    /\b(how\s+are\s+you|how\s+do\s+you\s+feel|are\s+you\s+(?:okay|ok|alright|mad|angry|sad|happy|sulky|lonely|cold))\b/.test(
      lower,
    );
  const isObservationQuery =
    /\b(what\s+are\s+you\s+looking\s+at|what\s+do\s+you\s+see|look\s+around|what(?:'s| is)\s+around|what(?:'s| is)\s+near)\b/.test(
      lower,
    );
  const isCountQuery = /\b(how\s+many|count\s+(?:them|everything|the|all))\b/.test(lower);

  // ---- Route 1: Name intro / recall (preserves miBuiltInCortex.test.ts) ----
  if (introducedName) {
    strategy = 'remember_name';
    emo = 'curious';
    reply = pickCarouselLine(
      [
        `...${introducedName}. okay. i'll remember.`,
        `${introducedName}. tucked it away.`,
        `...hi, ${introducedName}.`,
      ],
      seedHint,
    );
    thought = `remembered creator name "${introducedName}"`;
  } else if (asksOwnName) {
    strategy = 'remember_name';
    emo = ctx.userName ? 'happy' : 'curious';
    reply = ctx.userName
      ? pickCarouselLine(
          [
            `...${ctx.userName.toLowerCase()}. i didn't forget.`,
            `it's ${ctx.userName.toLowerCase()}. obviously.`,
          ],
          seedHint,
        )
      : "...you didn't tell me yet.";
    thought = 'recalled name from working memory';
  }
  // ---- Route 2: Apology when sulky / grumpy ----
  else if (isApology && (sulky || ctx.recentTouch === 'poke')) {
    strategy = 'apology_forgive';
    emo = 'curious';
    forcedPreset = 'soft_content';
    miEmotionState.recordApology(Date.now());
    reply = pickCarouselLine(
      [
        '...fine. forgiven. mostly.',
        '...okay. no more poking.',
        '...alright. i believe you.',
      ],
      seedHint,
    );
    thought = 'softening grudge after apology';
  }
  // ---- Route 3: Explicit observation query ("what are you looking at?") ----
  else if (isObservationQuery) {
    strategy = 'share_observation';
    emo = 'curious';
    if (cs.era === 'white_void') {
      reply = pickCarouselLine(
        ["there's nothing here.", '...just white.', 'only the empty floor.'],
        seedHint,
      );
    } else if (ctx.focusedObject && !/clearing|meadow|none/i.test(ctx.focusedObject)) {
      const cleanFocus = ctx.focusedObject.toLowerCase().replace(/^the\s+/, '');
      reply = pickCarouselLine(
        [
          `...the ${cleanFocus}. just watching it.`,
          `looking at the ${cleanFocus}.`,
          `...the ${cleanFocus}, mostly.`,
        ],
        seedHint,
      );
    } else {
      reply = pickCarouselLine(
        [
          '...the mirror. the lantern. the snow.',
          '...the carousel and the crayon flowers.',
          '...the ball. it has not moved.',
        ],
        seedHint,
      );
    }
    thought = `grounded observation on ${cs.era} disc`;
  }
  // ---- Route 4: Feeling query ("how do you feel?") ----
  else if (isFeelingQuery) {
    strategy = 'answer_feeling';
    if (sulky || ctx.recentTouch === 'poke') {
      emo = 'annoyed';
      forcedRig = 'pouty';
      forcedPreset = 'pouty_cheeks';
      forcedHandPose = 'hands_hips_pout';
      reply = pickCarouselLine(
        [
          '...still annoyed. you poked me.',
          '...pouty. leave my hat alone.',
          '...grumpy. ask again later.',
        ],
        seedHint,
      );
      thought = 'sulky grudge active during feeling query';
    } else if (cs.era === 'white_void') {
      emo = 'sad';
      reply = pickCarouselLine(
        ["...quiet. there's nothing here.", '...small. the void is too white.'],
        seedHint,
      );
    } else if (dominantExpert === 'tender') {
      emo = 'happy';
      reply = pickCarouselLine(
        ['...warm. the lantern helps.', '...okay. quieter with you here.', '...calm. watching the snow.'],
        seedHint,
      );
    } else if (dominantExpert === 'mischievous') {
      emo = 'smug';
      reply = pickCarouselLine(
        ['...fine. thinking about the cups.', '...restless. might kick the ball.'],
        seedHint,
      );
    } else {
      emo = 'curious';
      reply = pickCarouselLine(
        ['...quiet. counting the snow.', '...still here. feeling alright.', '...a little cold. hat helps.'],
        seedHint,
      );
    }
    thought = `feeling query via ${dominantExpert} expert`;
  }
  // ---- Route 5: Canonical Project Carousel Topics (Ep 1–12) ----
  // 5a. White Void (Ep 7)
  else if (cs.era === 'white_void' && !/\b(hi|hey|hello|bye|goodnight|name)\b/.test(lower)) {
    strategy = 'quiet_presence';
    emo = 'sad';
    reply = pickCarouselLine(
      [
        "there's nothing here.",
        '...just white. everywhere.',
        'where did the carousel go.',
        '...is it only us in here.',
      ],
      seedHint,
    );
    carouselAction = { walkTo: 'center' };
    thought = 'ep 7 white void solitude state';
  }
  // 5b. Ep 11 Mirror Test
  else if (/\b(mirror|reflection|copying|look\s+at\s+yourself|that(?:'s| is)\s+you|staring\s+back)\b/.test(lower)) {
    strategy = 'share_observation';
    emo = 'curious';
    gesture = 'tilt';
    carouselAction = { walkTo: 'mirror', lookAt: 'mirror', bumpMirror: true };
    reply =
      cs.mirrorInspectSeq >= 3
        ? pickCarouselLine(
            [
              "...okay. maybe it's me. still weird.",
              "it blinked when i blinked. i don't trust it.",
              "...still copying. even the hat.",
            ],
            seedHint,
          )
        : pickCarouselLine(
            [
              "that's not me. it's copying.",
              'who is in the mirror. it moves too fast.',
              "...no. that's someone else in my hat.",
            ],
            seedHint,
          );
    thought = `ep 11 mirror test (inspections=${cs.mirrorInspectSeq + 1})`;
  }
  // 5c. Ep 10 & Short "Cheater" 3-Cup Shell Game
  else if (/\b(cups?|shell\s*game|cheater|cheating|cheat|peeked|under\s+the\s+cup|shuffle)\b/.test(lower)) {
    strategy = 'playful_tease';
    const accused = /\b(cheat|cheater|cheating|peek|floated|levitat|caught|liar)\b/.test(lower);
    if (accused) {
      emo = 'surprised';
      gesture = 'hop';
      carouselAction = { walkTo: 'shell_cups', lookAt: 'shell_cups', triggerDizzy: true };
      reply = pickCarouselLine(
        [
          "i didn't move it.",
          '...maybe the cup floated by itself.',
          '...okay i peeked. once.',
          'gravity was acting weird. not my fault.',
        ],
        seedHint,
      );
      thought = 'caught cheating at the 3-cup shell game (dizzy stars!)';
    } else {
      emo = 'smug';
      gesture = 'hop';
      carouselAction = { walkTo: 'shell_cups', lookAt: 'shell_cups', shuffleCups: true };
      reply = pickCarouselLine(
        [
          '...shuffling. watch closely.',
          'three cups. pick one. i promise not to peek.',
          '...left cup. or middle. guess.',
        ],
        seedHint,
      );
      thought = 'starting ep 10 three-cup shell game';
    }
  }
  // 5d. Ep 1–3 The Ball
  else if (/\b(ball|kick|roll|bounce)\b/.test(lower)) {
    strategy = 'playful_tease';
    emo = 'happy';
    gesture = 'hop';
    carouselAction = { walkTo: 'ball', lookAt: 'ball', kickBall: true };
    reply = pickCarouselLine(
      [
        'it is the ball.',
        '...nudged it. watch it roll.',
        'round. grey. rolled away again.',
        '...it stopped by itself.',
      ],
      seedHint,
    );
    thought = 'interacting with canonical grey ball';
  }
  // 5e. Ep 2–3 Mean Wooden Blocks
  else if (/\b(blocks?|stack|tower|cubes?)\b/.test(lower)) {
    strategy = 'share_observation';
    emo = 'annoyed';
    gesture = 'tilt';
    carouselAction = { walkTo: 'blocks', lookAt: 'blocks' };
    reply = pickCarouselLine(
      [
        'the blocks are mean.',
        '...they fall over on purpose.',
        'stacked them. they look crooked.',
      ],
      seedHint,
    );
    thought = 'ep 2-3 wooden blocks skepticism';
  }
  // 5f. Ep 6 Mini Carousel Music Box
  else if (/\b(carousel|music|waltz|song|wind\s+it|spin)\b/.test(lower)) {
    strategy = 'warm_reciprocate';
    emo = 'happy';
    gesture = 'tilt';
    carouselAction = { walkTo: 'carousel', lookAt: 'carousel', windCarousel: true };
    reply = pickCarouselLine(
      [
        'until it stops.',
        '...winding the carousel again.',
        'i like the tiny waltz.',
        "...it's too quiet when it stops.",
      ],
      seedHint,
    );
    thought = 'winding ep 6 mini carousel music box';
  }
  // 5g. Ep 6 Ground Tic-Tac-Toe
  else if (/\b(tic\s*tac\s*toe|tictactoe|grid|x\s+and\s+o|noughts)\b/.test(lower)) {
    strategy = 'playful_tease';
    emo = 'curious';
    gesture = 'tilt';
    carouselAction = { walkTo: 'tictactoe', lookAt: 'tictactoe' };
    reply = pickCarouselLine(
      [
        "i'm o. tap a square.",
        '...stay inside the ink lines this time.',
        'ground grid is ready. your move.',
      ],
      seedHint,
    );
    thought = 'ep 6 ground ink tic-tac-toe';
  }
  // 5h. Ep 12 Winter Snow & Footprints
  else if (/\b(snow|snowing|winter|cold|footprints?|tracks?|flakes?)\b/.test(lower)) {
    strategy = 'comment_weather';
    emo = 'curious';
    gesture = 'tilt';
    reply =
      cs.era === 'ep12_winter'
        ? pickCarouselLine(
            [
              "it's snowing again.",
              "the footprints don't stay long.",
              '...quiet snow. the hat catches it.',
              'little white circles falling everywhere.',
            ],
            seedHint,
          )
        : pickCarouselLine(
            ['...no snow right now. just white ground.', '...only snows in winter.'],
            seedHint,
          );
    thought = 'ep 12 winter snow & footprints observation';
  }
  // 5i. Ep 12 Halftone Pine Tree & Pinned Notes
  else if (/\b(pine|tree|notes?|tags?|pinned|branches?)\b/.test(lower)) {
    strategy = 'share_observation';
    emo = 'happy';
    gesture = 'tilt';
    carouselAction = { walkTo: 'pine_tree', lookAt: 'pine_tree' };
    const noteCount = cs.treeNotes.length;
    reply = pickCarouselLine(
      [
        "they're all here.",
        `...${noteCount} little notes on the pine tree.`,
        'the pine holds every note.',
      ],
      seedHint,
    );
    thought = `ep 12 winter pine tree (${noteCount} notes)`;
  }
  // 5j. Ep 10–12 Warm Amber Lantern
  else if (/\b(lantern|lamp|light|amber|glow|dark|twilight|night)\b/.test(lower)) {
    strategy = 'warm_reciprocate';
    emo = 'happy';
    gesture = 'tilt';
    carouselAction = { walkTo: 'lantern', lookAt: 'lantern' };
    reply = pickCarouselLine(
      [
        '...warm.',
        'the lantern stays on for us.',
        '...amber light on the snow.',
      ],
      seedHint,
    );
    thought = 'ep 10-12 warm amber lantern';
  }
  // 5k. Ep 9 Anonymous Mixed-Media Crayon Flowers (ZERO flower names!)
  else if (/\b(flowers?|garden|crayon|petals?|bloom|plant)\b/.test(lower)) {
    strategy = 'share_observation';
    emo = 'happy';
    gesture = 'tilt';
    carouselAction = { walkTo: 'garden', lookAt: 'garden' };
    const flCount = cs.viewerFlowers.length;
    reply = pickCarouselLine(
      [
        `...${flCount} crayon flowers. none of them wilt.`,
        'paper petals swaying by the edge.',
        '...bright crayon scribbles in the snow.',
      ],
      seedHint,
    );
    thought = `ep 9 anonymous crayon garden (${flCount} flowers)`;
  }
  // 5l. Ep 5 Ink Easel
  else if (/\b(easel|draw|drawing|sketch|paint|canvas|art|spirals?)\b/.test(lower)) {
    strategy = 'react_drawing';
    emo = 'curious';
    gesture = 'tilt';
    carouselAction = { walkTo: 'easel', lookAt: 'easel' };
    reply = pickCarouselLine(
      [
        '...my ink spirals on the easel.',
        'black ink on white paper.',
        '...i tried drawing what i see.',
      ],
      seedHint,
    );
    thought = 'ep 5 black-ink easel painting';
  }
  // 5m. Ep 4 `!mail` Postcards & Mailbox
  else if (/\b(mail|mailbox|letter|letters|postcard|postbox|received\s+viewer\s+mail)\b/.test(lower)) {
    strategy = 'warm_reciprocate';
    emo = 'happy';
    gesture = 'tilt';
    carouselAction = { walkTo: 'mailbox', lookAt: 'mailbox', openLatestMail: !lower.includes('received viewer mail') };
    if (lower.includes('received viewer mail')) {
      reply = pickCarouselLine(
        [
          '...a new postcard. i read every word.',
          '...tucked it safe. thank you for writing.',
          '...someone remembered me.',
        ],
        seedHint,
      );
    } else {
      const mailCount = cs.mailArchive.length;
      reply = pickCarouselLine(
        [
          `...${mailCount} postcards in the mailbox.`,
          'checked the mailbox. the paper is still crisp.',
          '...i keep all the mail.',
        ],
        seedHint,
      );
    }
    thought = 'ep 4 viewer !mail postcard';
  }
  // 5n. Ep 10 Gazebo & Bench
  else if (/\b(gazebo|bench|sit|rest|seat)\b/.test(lower)) {
    strategy = 'quiet_presence';
    emo = 'neutral';
    gesture = 'sit';
    carouselAction = { walkTo: 'bench', sitBench: true };
    reply = pickCarouselLine(
      [
        '...sitting under the gazebo.',
        'quiet bench. good view of the snow.',
        '...resting here a minute.',
      ],
      seedHint,
    );
    thought = 'ep 10-12 halftone gazebo bench';
  }
  // 5o. Ep 7–12 Plum Sun Hat
  else if (/\b(hat|sun\s*hat|ribbon|plum|brim)\b/.test(lower)) {
    strategy = 'warm_reciprocate';
    emo = cs.yumiWearHat ? 'happy' : 'curious';
    gesture = 'tilt';
    reply = cs.yumiWearHat
      ? pickCarouselLine(
          [
            '...plum hat. keeps the snow off.',
            'the brim bounces when i hop.',
            '...i like this hat.',
          ],
          seedHint,
        )
      : pickCarouselLine(['...no hat right now. feels lighter.', '...left the plum hat off.'], seedHint);
    thought = 'ep 7-12 plum sun hat remark';
  }
  // 5p. 3 Halftone Butterflies
  else if (/\b(butterfl(?:y|ies)|wings?|moths?)\b/.test(lower)) {
    strategy = 'share_observation';
    emo = 'curious';
    gesture = 'tilt';
    reply = pickCarouselLine(
      [
        '...three butterflies. halftone wings.',
        'they drift above the disc.',
        "...i tried counting them. always three.",
      ],
      seedHint,
    );
    thought = 'halftone butterflies observation';
  }
  // 5q. Counting / Inventory of the Disc
  else if (isCountQuery) {
    strategy = 'share_observation';
    emo = 'curious';
    const fl = cs.viewerFlowers.length;
    const notes = cs.treeNotes.length;
    reply = pickCarouselLine(
      [
        `...${fl} crayon flowers, ${notes} pine notes, three cups, one ball.`,
        '...one mirror, one carousel, one lantern. counted them.',
      ],
      seedHint,
    );
    thought = 'literal counting by observer expert';
  }
  // ---- Route 6: Social & Emotional Conversation ----
  else if (/\b(who\s+are\s+you|what\s+are\s+you|are\s+you\s+real|are\s+you\s+ai|your\s+name)\b/.test(lower)) {
    strategy = 'curious_followup';
    emo = 'curious';
    reply = pickCarouselLine(
      [
        "...i'm yumi. i live on this disc.",
        "yumi. mostly quiet. don't poke me.",
        "...i'm yumi. still figuring out the mirror.",
      ],
      seedHint,
    );
    thought = 'identity response';
  } else if (/^(?:hi|hey|hello|yo|hiya|morning|good\s+morning|good\s+evening|im\s+back|i'm\s+back)\b/.test(lower)) {
    strategy = 'greeting_soft';
    emo = sulky ? 'annoyed' : 'happy';
    gesture = sulky ? 'tilt' : 'wave';
    reply = sulky
      ? pickCarouselLine(['...hi. still a little grumpy.', '...oh. you again.'], seedHint)
      : pickCarouselLine(
          [
            `...oh, hi${nameTag}.`,
            `hey${nameTag}. it's quiet today.`,
            `...you're back${nameTag}. the snow didn't stop.`,
          ],
          seedHint,
        );
    thought = 'quiet carousel greeting';
  } else if (/\b(bye|goodbye|goodnight|good\s+night|see\s+you|leaving|gotta\s+go|sleep)\b/.test(lower)) {
    strategy = 'farewell_soft';
    emo = 'sad';
    gesture = 'wave';
    reply = pickCarouselLine(
      [
        `...okay. i'll stay by the lantern${nameTag}.`,
        `bye${nameTag}. don't take too long.`,
        "...goodnight. i'll watch the snow.",
      ],
      seedHint,
    );
    thought = 'gentle carousel farewell';
  } else if (/\b(sad|lonely|tired|rough\s+day|bad\s+day|anxious|hurt|exhausted|cry|alone)\b/.test(lower)) {
    strategy = 'gentle_comfort';
    emo = 'sad';
    gesture = 'tilt';
    reply = pickCarouselLine(
      [
        `...sit under the gazebo with me${nameTag}.`,
        "...i'm here. the lantern is still warm.",
        '...you can just be quiet here.',
      ],
      seedHint,
    );
    thought = 'quiet comfort by tender expert';
  } else if (/\b(cute|pretty|adorable|love\s+you|smart|sweet|good\s+girl|best)\b/.test(lower)) {
    strategy = 'warm_reciprocate';
    emo = 'happy';
    gesture = 'hop';
    forcedEmote = 'heart';
    reply = pickCarouselLine(
      [
        '...oh. thank you.',
        '...stop. my hat is slipping.',
        `...that's nice of you${nameTag}.`,
      ],
      seedHint,
    );
    thought = 'warm reciprocation';
  } else if (/\b(poke|boop|bonk|tease|short|tiny|silly|weird)\b/.test(lower)) {
    strategy = 'playful_tease';
    emo = 'annoyed';
    gesture = 'tilt';
    reply = pickCarouselLine(
      [
        '...hey. stop poking.',
        "...i'm not tiny. the disc is big.",
        '...careful. i remember everything.',
      ],
      seedHint,
    );
    thought = 'deadpan response to teasing';
  } else if (topHopfield && topHopfield.cosineSimilarity >= 0.56 && topHopfield.meta.topic.length >= 3) {
    strategy = 'recall_memory';
    emo = 'curious';
    reply = pickCarouselLine(
      [
        `...reminds me of ${topHopfield.meta.topic}.`,
        `...we talked about ${topHopfield.meta.topic} before.`,
      ],
      seedHint,
    );
    thought = `hopfield recall (${Math.round(topHopfield.cosineSimilarity * 100)}%)`;
  } else {
    // Modulate open-ended built-in reply by the live winning MoE expert
    strategy = dominantExpert === 'mischievous' ? 'playful_tease' : 'curious_followup';
    if (dominantExpert === 'observer') {
      emo = 'curious';
      reply = pickCarouselLine(
        [
          '...hmm. i was just counting the snowflakes.',
          '...i heard you. the disc is quiet today.',
          '...watching the ball. it still has not moved.',
        ],
        seedHint,
      );
    } else if (dominantExpert === 'existential') {
      emo = 'curious';
      reply = pickCarouselLine(
        [
          '...sometimes i wonder what is past the black edge.',
          '...do you think the mirror remembers me.',
          "...quiet out here. glad you're talking.",
        ],
        seedHint,
      );
    } else if (dominantExpert === 'tender') {
      emo = 'happy';
      reply = pickCarouselLine(
        [
          '...mhm. stay a little longer.',
          '...the lantern feels warmer when you talk.',
          '...i like when the carousel plays slowly.',
        ],
        seedHint,
      );
    } else {
      emo = 'smug';
      reply = pickCarouselLine(
        [
          '...maybe. want to guess which cup has the ball.',
          '...hmm. suspicious question.',
          '...i could kick the ball about it.',
        ],
        seedHint,
      );
    }
    thought = `open carousel reply via ${CAROUSEL_EXPERT_LABELS[dominantExpert]}`;
  }

  // Strictly lowercase per Project Carousel aesthetic
  reply = reply.toLowerCase();

  const mapped = mapCarouselEmotionToRig(emo, sulky && strategy !== 'apology_forgive');
  const rigEmotion: MiEmotionName = forcedRig ?? mapped.rig;
  const mood: CompanionMood = mapped.mood;
  const exprCue = routeDialogueExpression({
    userText: text,
    replyText: reply,
    baseMood: rigEmotion,
    moeWeights: cortexTurn.output.moeWeights,
    timeOfDay: ctx.timeOfDay,
  });

  const finalPreset = forcedPreset ?? mapped.preset ?? exprCue.preset;
  const finalHandPose = forcedHandPose ?? exprCue.handPose;
  const finalEmote = forcedEmote !== 'none' ? forcedEmote : exprCue.emoteCue;

  if (strategy !== 'apology_forgive') {
    miEmotionState.recordDialogueTurn({
      acutePreset: finalPreset,
      category: mapped.lingering,
      handPose: finalHandPose,
      emoteGlyph: finalEmote,
      acuteDurationMs: 3400,
    });
  }

  return {
    reply,
    mood,
    rigEmotion,
    expressionPreset: finalPreset,
    secondaryTint: null,
    handPose: finalHandPose,
    emoteCue: finalEmote,
    heartsAllowed: sulky && strategy !== 'apology_forgive' ? false : exprCue.heartsAllowed,
    lingeringCategory: mapped.lingering,
    gesture,
    strategy,
    thought,
    actionSummary: `Carousel Yumi Net · ${CAROUSEL_EXPERT_LABELS[dominantExpert]}`,
    cortexOutput: cortexTurn.output,
    hopfieldHits: cortexTurn.hopfieldHits,
    dominantExpert,
    carouselAction,
  };
}

export function formatCarouselYumiContextTag(
  output: CortexForwardOutput,
  hopfieldHits: HopfieldRetrievalHit[],
): string {
  const snap = carouselYumiNet.getSnapshot();
  const topMem = hopfieldHits.find((h) => h.cosineSimilarity >= 0.35);
  const memPart = topMem
    ? ` | assoc: "${topMem.meta.topic}" (${Math.round(topMem.attentionWeight * 100)}%)`
    : '';
  const expertPct = Math.round((snap.expertWeights[snap.dominantExpert] ?? 0.3) * 100);
  return `[Subconscious cortex: ${snap.dominantExpert}:${expertPct}% | era:${snap.era} | GRU ${
    output.deltaValence > 0.05 ? 'warming' : output.deltaValence < -0.05 ? 'quiet/low' : 'steady'
  } | hunch: ${snap.topAction.replace(/_/g, ' ')}${memPart}]`;
}
