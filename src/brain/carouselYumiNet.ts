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
import { worldStore } from '../store/worldStore';
import { miWorldModel } from './miWorldModel';
import {
  miBuiltInCortex,
  type CortexDialogueStrategy,
  type CortexForwardOutput,
  type HopfieldRetrievalHit,
  type MiBuiltInCortex,
} from './miBuiltInCortex';
import {
  detectUserOffenseSeverity,
  detectUserWarmthKind,
  miEmotionState,
  type LingeringCategory,
} from './miEmotionState';
import { miBrainWorker } from './miBrainWorker';
import { miGameStateEngine } from './miGameStateEngine';
import type { BuiltInReplyResult, BuiltInSceneContext } from './miBuiltInResponder';
import {
  pickCarouselActivityBundle,
  type CarouselDialogueActivity,
  type CarouselDialogueContext,
  type CarouselDialogueMood,
  type CarouselSyncedDialogue,
} from './carouselDialogueBank';
import { resetDialogueHistory } from './miDialogueBank';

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
  pickUpObject?: 'ball' | 'block' | 'lantern' | 'watering_can';
  throwCarried?: boolean;
  dropCarried?: boolean;
  toppleBlocks?: boolean;
  restackBlocks?: boolean;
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
  resetDialogueHistory();
}

function extractConversationTopic(cleanText: string): string | null {
  const m =
    cleanText.match(
      /\b(?:about|think of|think about|like|love|hate|prefer|feel about|opinion on|favorite)\s+(?:the\s+|a\s+|an\s+|my\s+)?([a-z0-9][a-z0-9\s'-]{1,26}?)(?:[?!.,]|$)/i,
    ) ??
    cleanText.match(/\b(?:is|are|was|were)\s+([a-z][a-z'-]{2,18})\s+(?:good|bad|real|cool|nice|pretty|weird|fun)\b/i);
  if (!m) return null;
  const raw = m[1].trim().toLowerCase().replace(/\s+/g, ' ');
  const blocked = new Set([
    'it',
    'that',
    'this',
    'me',
    'you',
    'here',
    'there',
    'now',
    'today',
    'anything',
    'something',
    'nothing',
    'what',
    'doing',
  ]);
  if (raw.length < 2 || blocked.has(raw)) return null;
  if (/\b(ko-?fi|planted\s+by|meadow|atelier|pinwheel|puddle|storybook)\b/i.test(raw)) {
    return null;
  }
  return raw;
}

function extractChoiceOptions(lower: string): [string, string] | null {
  const m = lower.match(
    /\b(?:do you (?:like|prefer|want)|which is better|rather|pick|choose)?\s*(?:between\s+)?([a-z][a-z\s'-]{1,16}?)\s+or\s+([a-z][a-z\s'-]{1,16}?)(?:[?!.,]|$)/i,
  );
  if (!m) return null;
  const a = m[1].trim().replace(/^(?:the|a|an|is|are|would you)\s+/i, '');
  const b = m[2].trim().replace(/^(?:the|a|an)\s+/i, '');
  if (a.length < 2 || b.length < 2 || a.length > 18 || b.length > 18) return null;
  if (/\b(ko-?fi|meadow|puddle|atelier|pinwheel|storybook)\b/i.test(`${a} ${b}`)) return null;
  return [a, b];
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
  const livePokeCount = Math.max(1, ctx.recentPokeCount ?? miEmotionState.getRecentPokeCount());
  const sulky = Boolean(ctx.sulkyActive || liveGrudge >= 0.42);
  const butterfliesPresent = cs.era !== 'white_void' && ctx.butterflyNearby !== false;
  const rawFocus = ctx.focusedObject ?? ctx.nearestLandmark;
  const safeFocus =
    rawFocus &&
    (!butterfliesPresent && /butterfl/i.test(rawFocus)
      ? null
      : /clearing|meadow|none|puddle|pinwheel|sprout|chime|telescope|picnic/i.test(rawFocus)
        ? null
        : rawFocus);
  const focusPhrase = safeFocus
    ? `the ${safeFocus.toLowerCase().replace(/^the\s+/, '')}`
    : cs.era === 'ep12_winter'
      ? 'the lantern'
      : 'the carousel';

  // 1. Run 128-dim Built-In Cortex so Hopfield associative memory & Observatory telemetry stay live
  const introducedName = extractNameInline(text);
  const knownName = introducedName ?? ctx.userName ?? null;
  const nameTag = knownName ? `, ${knownName.toLowerCase()}` : '';

  const cortexTurn = cortex.processEvent({
    text: text || 'quiet',
    slot2Embedding: ctx.slot2Embedding ?? null,
    drives: ctx.drives,
    eventLabel: `carousel · ${text.slice(0, 22) || 'idle'}`,
    storeInHopfield: Boolean(introducedName) || text.split(/\s+/).filter(Boolean).length >= 3,
    hopfieldMeta: {
      topic: introducedName
        ? `user name: ${introducedName}`
        : lower.replace(/[?!.]+$/g, '').slice(0, 42) || 'carousel disc',
      emotionTag: sulky ? 'pouty' : ctx.currentMood ?? 'curious',
      landmark: (safeFocus ?? 'disc').slice(0, 24),
      snippet: text.slice(0, 96),
      rewardValence: /\b(sorry|love|warm|nice|pretty|thank|thanks|good|cute|sweet|hug|friend)\b/.test(lower)
        ? 0.72
        : /\b(mean|bad|hate|shut up|poke|bonk|stupid|annoying)\b/.test(lower)
          ? -0.55
          : 0.2,
    },
    hopfieldTopK: 4,
    emitUi: true,
  });

  // 2. Gather REAL live spatial, sensory, physical-event, and multi-turn conversational context
  const ws = worldStore.getState();
  const anim = worldStore.anim;
  const livePosX = Number.isFinite(anim.position[0]) ? anim.position[0] : 0;
  const livePosZ = Number.isFinite(anim.position[2]) ? anim.position[2] : 0;
  const liveSpeed = Math.hypot(anim.velocity[0] || 0, anim.velocity[1] || 0);
  const liveFacing = Number.isFinite(anim.facingAngle) ? anim.facingAngle : 0;
  const carouselSpinningNow = Boolean(ws.carouselSpinning);
  const heldPropNow = anim.heldProp && anim.heldProp !== 'none' ? anim.heldProp : ws.heldProp;
  const isSittingNow = Boolean(anim.isSitting);
  const isDrawingNow = Boolean(anim.isDrawing);
  const isNappingNow = Boolean(anim.isNapping);
  const cameraVeryClose = Number.isFinite(anim.cameraProximity) && anim.cameraProximity < 3.4;
  const brainDomEmotion = anim.dominantEmotion || 'curious';

  const perceivedAll = miWorldModel
    .getPerceivedObjects()
    .filter((o) => o.category !== 'sky' && (butterfliesPresent || o.id !== 'butterflies'));
  const nearestObj = perceivedAll[0] ?? null;
  const aheadObj = perceivedAll.find((o) => o.relativeDir === 'ahead') ?? null;
  const behindObj = perceivedAll.find((o) => o.relativeDir === 'behind me') ?? null;
  const leftObj = perceivedAll.find((o) => o.relativeDir === 'to my left') ?? null;
  const rightObj = perceivedAll.find((o) => o.relativeDir === 'to my right') ?? null;
  const liveRecentEvents = ws.recentEvents.slice(-3);

  // Read last companion & user turns from transcript for genuine multi-turn continuity
  const transcriptTail = ws.transcript.slice(-6);
  const lastYumiTurn = [...transcriptTail].reverse().find((m) => m.role === 'companion') ?? null;
  const lastUserTurn =
    [...transcriptTail]
      .reverse()
      .find((m) => m.role === 'user' && m.text.trim().toLowerCase() !== lower) ?? null;

  // Step Project Carousel Yumi Neural Network with REAL live disc sensory state
  const yumiOut = yumiNet.step(
    {
      x: livePosX,
      z: livePosZ,
      speed: liveSpeed,
      facingAngle: liveFacing,
      era: cs.era,
      lanternLit: carouselLiveRef.lanternIntensity > 0.15,
      carouselSpinning: carouselSpinningNow,
      creatorRecentChat: 1.0,
      hasActiveMail: Boolean(cs.activeMailCard),
      mirrorInspectCount: cs.mirrorInspectSeq,
      butterfliesVisible: butterfliesPresent,
      wearingHat: cs.yumiWearHat,
      grudgeScore: liveGrudge,
      ballPos: anim.ballWorldPos ?? undefined,
      drives: {
        curiosity: ctx.drives?.curiosity ?? yumiNet.drives.curiosity,
        loneliness: ctx.drives?.loneliness ?? yumiNet.drives.loneliness,
        mischief: yumiNet.drives.mischief,
        warmth: ctx.drives?.affection ?? yumiNet.drives.warmth,
        patience: sulky ? 0.2 : yumiNet.drives.patience,
        energy: ctx.drives?.energy ?? yumiNet.drives.energy,
      },
    },
    0.35,
    true,
  );

  // Feed tiny online TD(0) reinforcement from conversational valence
  if (/\b(love|thank|thanks|cute|warm|nice|good job|pretty|miss you|sorry|hug)\b/.test(lower)) {
    yumiNet.learnFromReward(0.35, 'creator_warmth');
  } else if (/\b(cheater|cheat|caught you|bonk|poke|mean|stupid)\b/.test(lower)) {
    yumiNet.learnFromReward(-0.22, 'creator_tease');
  }

  const dominantExpert = yumiOut.dominantExpert;
  const seedHint =
    text.length * 7 +
    cs.mirrorInspectSeq * 3 +
    Math.round(yumiOut.gruNorm * 31) +
    (knownName?.length ?? 0) * 5;

  const filteredHopfield = butterfliesPresent
    ? cortexTurn.hopfieldHits
    : cortexTurn.hopfieldHits.filter(
        (h) => !/butterfl/i.test(h.meta.topic) && !/butterfl/i.test(h.meta.snippet),
      );
  const topHopfield =
    filteredHopfield.find(
      (h) =>
        h.meta.snippet.toLowerCase() !== lower &&
        h.cosineSimilarity >= 0.44 &&
        !/\b(ko-?fi|planted\s+by|meadow|atelier|pinwheel|puddle|storybook)\b/i.test(h.meta.topic),
    ) ?? null;

  const bankCtx: CarouselDialogueContext = {
    prop: focusPhrase,
    weather: cs.era === 'ep12_winter' ? 'snow' : ctx.weather,
    timeOfDay: cs.era === 'twilight' ? 'twilight' : ctx.timeOfDay,
    userName: knownName,
    memoryTopic:
      topHopfield?.meta.topic ??
      (ctx.recentTopic && (butterfliesPresent || !/butterfl/i.test(ctx.recentTopic))
        ? ctx.recentTopic
        : null),
    pokeCount: livePokeCount,
    seed: seedHint,
    butterfliesPresent,
    grudgeScore: liveGrudge,
    era: cs.era,
    mirrorInspections: cs.mirrorInspectSeq,
    flowerCount: cs.viewerFlowers.length,
    noteCount: cs.treeNotes.length,
    mailCount: cs.mailArchive.length,
    wearingHat: cs.yumiWearHat,
    isFirstPerson: ctx.avatarPresence?.isFirstPerson ?? false,
    recentHugCount: ctx.avatarPresence?.recentHugCount ?? 0,
  };

  const pickSynced = (
    activity: CarouselDialogueActivity,
    moodOverride?: CarouselDialogueMood,
    extra?: Partial<CarouselDialogueContext>,
  ): CarouselSyncedDialogue =>
    pickCarouselActivityBundle(activity, moodOverride ?? yumiOut.topEmotion, {
      ...bankCtx,
      ...extra,
    });

  let reply = '';
  let strategy: CortexDialogueStrategy = 'quiet_presence';
  let emo: CarouselEmotionId = yumiOut.topEmotion;
  let gesture: CompanionGesture = 'tilt';
  let forcedPreset: MiExpressionPresetId | null = null;
  let forcedSecondaryTint: MiExpressionPresetId | null = null;
  let forcedHandPose: MiHandPoseId | null = null;
  let forcedEmote: MiEmoteGlyphKind = 'none';
  let forcedRig: MiEmotionName | null = null;
  let forcedLingering: LingeringCategory | null = null;
  let forcedHeartsAllowed: boolean | null = null;
  let thought = `carousel net · ${CAROUSEL_EXPERT_LABELS[dominantExpert]}`;
  let carouselAction: CarouselReplyActionDirective | undefined;

  const applyBundle = (b: CarouselSyncedDialogue) => {
    reply = b.text;
    emo =
      b.mood === 'happy' ||
      b.mood === 'smug' ||
      b.mood === 'annoyed' ||
      b.mood === 'sad' ||
      b.mood === 'sleepy' ||
      b.mood === 'surprised' ||
      b.mood === 'curious'
        ? b.mood
        : 'neutral';
    forcedRig = b.rigEmotion;
    forcedPreset = b.expression;
    forcedSecondaryTint = b.secondaryTint;
    forcedHandPose = b.posture;
    forcedEmote = b.emoteCue;
    gesture = b.gesture;
    forcedLingering = b.lingeringCategory;
    forcedHeartsAllowed = b.heartsAllowed;
  };

  const av = ctx.avatarPresence;
  const asksOwnName = /\b(what(?:'s| is)\s+my\s+name|do\s+you\s+(?:know|remember)\s+my\s+name|who\s+am\s+i)\b/.test(
    lower,
  );
  const isApology = /\b(sorry|apologize|my bad|forgive|didn't mean|didnt mean)\b/.test(lower);
  const isFeelingQuery =
    /\b(how\s+are\s+you|how\s+do\s+you\s+feel|are\s+you\s+(?:okay|ok|alright|mad|angry|sad|happy|sulky|lonely|cold|tired|sleepy|bored))\b/.test(
      lower,
    );
  const isObservationQuery =
    /\b(what\s+are\s+you\s+looking\s+at|what\s+do\s+you\s+see|look\s+around|what(?:'s| is)\s+around|what(?:'s| is)\s+near)\b/.test(
      lower,
    );
  const isSpatialLocationQuery =
    /\b(where\s+are\s+you|what(?:'s| is)\s+(?:next\s+to|beside|behind|in\s+front\s+of|to\s+your\s+left|to\s+your\s+right)\s+you|what\s+are\s+you\s+(?:standing\s+by|near|holding)|are\s+you\s+(?:sitting|holding|napping|drawing)|what\s+are\s+you\s+doing)\b/.test(
      lower,
    );
  const isRecentEventQuery =
    /\b(what\s+did\s+i\s+(?:just\s+)?do|what\s+just\s+happened|did\s+you\s+see\s+that|what(?:'s| is)\s+(?:happening|going\s+on)|notice\s+anything)\b/.test(
      lower,
    );
  const isMailContentQuery =
    /\b(what\s+does\s+the\s+(?:mail|letter|postcard|card)\s+say|who\s+sent\s+(?:the\s+|that\s+)?(?:mail|letter|postcard)|read\s+(?:the\s+|me\s+the\s+)?(?:mail|letter|postcard))\b/.test(
      lower,
    );
  const isShortFollowUp =
    /^(?:why\??|how\s+come\??|really\??|wait\s+really\??|tell\s+me\s+more\.?|more\??|what\s+do\s+you\s+mean\??|wdym\??|and\s+then\??|what\s+about\s+it\??|about\s+what\??|like\s+what\??|huh\??|wait\s+what\??|yes\.?!*|yeah\.?!*|yep\.?!*|sure\.?!*|no\.?!*|nope\.?!*|nah\.?!*|okay\.?!*|ok\.?!*|mhm\.?!*|oh\??|same\.?!*|me\s+too\.?!*)$/.test(
      lower,
    );
  const isCountQuery = /\b(how\s+many|count\s+(?:them|everything|the|all))\b/.test(lower);
  const isHugPrompt =
    /\b(hug\s+me|can\s+i\s+hug\s+you|give\s+me\s+a\s+hug|want\s+a\s+hug|need\s+a\s+hug|come\s+hug|let\s+me\s+hug|^hug!?$)\b/i.test(
      lower,
    );
  const isFollowMePrompt =
    /\b(follow\s+me|come\s+walk\s+with\s+me|walk\s+with\s+me|walk\s+beside\s+me)\b/i.test(lower);
  const isSitWithMePrompt = /\b(sit\s+with\s+me|sit\s+beside\s+me|come\s+sit\s+here)\b/i.test(lower);
  const isStayHerePrompt = /\b(stay\s+here|wait\s+here|stop\s+following)\b/i.test(lower);
  const isLookAtMePrompt = /\b(look\s+at\s+me|look\s+over\s+here|eyes\s+on\s+me)\b/i.test(lower);
  const isRecallDoodlePrompt =
    Boolean(ctx.lastAutoDoodle) &&
    /\b(what\s+(?:did\s+you|are\s+you|have\s+you)\s+(?:draw|sketch|doodl)|your\s+(?:drawing|sketch|doodle)|show\s+me\s+(?:what\s+you\s+drew|your\s+drawing)|what\s+is\s+that\s+(?:drawing|sketch|doodle))\b/i.test(
      lower,
    );

  // ---- Route 0a: Active 20 Questions (both roles) & Sketch Pictionary (offline / built-in parity) ----
  const gameSnapNow = miGameStateEngine.getSnapshot();
  const gameJustUpdated = Date.now() - gameSnapNow.twentyQ.updatedAt < 4500;
  if (
    !gameSnapNow.twentyQ.active &&
    gameSnapNow.twentyQ.role === 'user_guesses' &&
    gameSnapNow.twentyQ.lastUserGuessOutcome === 'won' &&
    gameSnapNow.twentyQ.secretWord &&
    gameJustUpdated
  ) {
    return {
      reply: `woah!! you actually got it—it was ${gameSnapNow.twentyQ.secretWord.word}! alright, that's one point for you.`,
      mood: 'happy',
      gesture: 'hop',
      strategy: 'play_invite',
      thought: `20 Questions won by friend (${gameSnapNow.twentyQ.secretWord.word})`,
      cortexOutput: cortexTurn.output,
      hopfieldHits: cortexTurn.hopfieldHits,
      expressionPreset: 'beaming_joy',
      secondaryTint: 'playful_spark',
      handPose: 'hands_rest',
      emoteCue: 'sparkle',
      rigEmotion: 'happy',
      lingeringCategory: 'playful',
      heartsAllowed: false,
      dominantExpert: 'mischievous',
      actionSummary: 'Carousel Mi Net · 20 Questions (Solved!)',
    };
  }

  if (gameSnapNow.activeKind === 'sketch_pictionary' && gameSnapNow.pictionary.active) {
    const pic = gameSnapNow.pictionary;
    if (pic.solved && Date.now() - pic.updatedAt < 4500) {
      return {
        reply: `yep!! you recognized my ${pic.targetLabel} right away—my sketchbook skills are unbeaten.`,
        mood: 'happy',
        gesture: 'hop',
        strategy: 'play_invite',
        thought: `Sketch Pictionary solved (${pic.targetLabel})`,
        cortexOutput: cortexTurn.output,
        hopfieldHits: cortexTurn.hopfieldHits,
        expressionPreset: 'proud_puff',
        secondaryTint: 'smug_cat',
        handPose: 'hands_rest',
        emoteCue: 'sparkle',
        rigEmotion: 'happy',
        lingeringCategory: 'playful',
        heartsAllowed: false,
        dominantExpert: 'mischievous',
        actionSummary: 'Carousel Mi Net · Sketch Pictionary (Solved!)',
      };
    }
    if (
      !pic.solved &&
      pic.guesses.length > 0 &&
      /\b(is\s+(?:that|it)|looks\s+like|did\s+you\s+draw|guess)\b/i.test(lower)
    ) {
      return {
        reply: `hmm, not quite—look a little closer at the ${pic.canvas}! i'm not spoiling it yet.`,
        mood: 'happy',
        gesture: 'tilt',
        strategy: 'play_invite',
        thought: `Sketch Pictionary teasing guess against "${pic.targetLabel}"`,
        cortexOutput: cortexTurn.output,
        hopfieldHits: cortexTurn.hopfieldHits,
        expressionPreset: 'teasing_wink',
        secondaryTint: 'smug_cat',
        handPose: 'hands_rest',
        emoteCue: 'none',
        rigEmotion: 'happy',
        lingeringCategory: 'playful',
        heartsAllowed: false,
        dominantExpert: 'mischievous',
        actionSummary: 'Carousel Mi Net · Sketch Pictionary',
      };
    }
  }

  if (gameSnapNow.activeKind === 'twenty_questions' && gameSnapNow.twentyQ.active) {
    const tq = gameSnapNow.twentyQ;
    if (tq.role === 'user_guesses' && tq.secretWord) {
      let secretReply: string;
      let secretExpr: MiExpressionPresetId = 'smug_cat';
      if (tq.turnCount <= 1) {
        secretReply = "ooh okay, i picked a secret word! ask me yes or no questions—i won't slip up.";
        secretExpr = 'playful_spark';
      } else if (tq.lastUserGuessOutcome === 'yes') {
        secretReply = 'yup! getting warmer—what else do you wanna ask?';
        secretExpr = 'beaming_joy';
      } else if (tq.lastUserGuessOutcome === 'no') {
        secretReply = 'nope! not quite—try another angle.';
        secretExpr = 'smug_cat';
      } else if (tq.lastUserGuessOutcome === 'hint') {
        secretReply = `alright, tiny hint: ${tq.secretWord.hint1}.`;
        secretExpr = 'teasing_wink';
      } else {
        secretReply = 'hmm, not that one—ask a yes or no question or ask for a hint!';
        secretExpr = 'curious_headtilt';
      }
      return {
        reply: secretReply,
        mood: 'happy',
        gesture: 'tilt',
        strategy: 'play_invite',
        thought: `20 Questions (holding secret "${tq.secretWord.word}")`,
        cortexOutput: cortexTurn.output,
        hopfieldHits: cortexTurn.hopfieldHits,
        expressionPreset: secretExpr,
        secondaryTint: 'playful_spark',
        handPose: 'hands_rest',
        emoteCue: tq.lastUserGuessOutcome === 'yes' ? 'sparkle' : 'none',
        rigEmotion: 'happy',
        lingeringCategory: 'playful',
        heartsAllowed: false,
        dominantExpert: 'mischievous',
        actionSummary: 'Carousel Mi Net · 20 Questions (Mi Secret)',
      };
    }
    const askedPool: ReadonlyArray<{ key: string; q: string }> = [
      { key: 'alive', q: 'ooh okay, game on! is it something alive?' },
      { key: 'small', q: 'hmm... is it smaller than a breadbox?' },
      { key: 'hold', q: 'interesting. can you hold it in one hand?' },
      { key: 'eat', q: 'okay, next clue—is it something you can eat or drink?' },
      { key: 'here', q: 'wait... is it something right here in my sketchbook world?' },
      { key: 'noise', q: 'does it make a sound or play music?' },
      { key: 'soft', q: 'is it soft or fluffy to touch?' },
      { key: 'cat', q: 'wait—i have a hunch! is it a cat?' },
      { key: 'snow', q: 'ooh wait... is it snow?' },
      { key: 'carousel', q: 'my guess: is it the mini carousel?' },
    ];
    const usedText = [
      ...tq.yesClues,
      ...tq.noClues,
      ...tq.wrongGuesses,
      tq.lastMiQuestion ?? '',
    ]
      .join(' ')
      .toLowerCase();
    const nextItem =
      askedPool.find((item) => !usedText.includes(item.key)) ??
      askedPool[tq.turnCount % askedPool.length];
    const isYesReaction = /^(?:yes|yeah|yep|yup|correct|right)\b/i.test(lower);
    const isNoReaction = /^(?:no|nope|nah|wrong)\b/i.test(lower);
    const leadIn =
      tq.turnCount <= 1
        ? ''
        : isYesReaction
          ? 'aha, knew it! '
          : isNoReaction
            ? 'ooh, tricky... '
            : '';
    const qReply =
      tq.turnCount <= 1
        ? nextItem.q
        : `${leadIn}${nextItem.q.replace(/^ooh okay, game on!\s*/i, '')}`;
    return {
      reply: qReply,
      mood: isNoReaction ? 'curious' : 'happy',
      gesture: 'tilt',
      strategy: 'play_invite',
      thought: `20 Questions turn ${tq.turnCount}: narrowing down clues`,
      cortexOutput: cortexTurn.output,
      hopfieldHits: cortexTurn.hopfieldHits,
      expressionPreset: isNoReaction ? 'pondering_hmm' : 'playful_spark',
      secondaryTint: 'curious_headtilt',
      handPose: 'hands_rest',
      emoteCue: isYesReaction ? 'sparkle' : 'none',
      rigEmotion: isNoReaction ? 'curious' : 'happy',
      lingeringCategory: 'playful',
      heartsAllowed: false,
      dominantExpert: 'mischievous',
      actionSummary: 'Carousel Mi Net · 20 Questions',
    };
  }

  // ---- Route 0: Avatar Co-Play, Hug & Auto-Doodle Working Memory ----
  if (isHugPrompt) {
    strategy = 'warm_reciprocate';
    const hugMood: CarouselDialogueMood = sulky
      ? 'annoyed'
      : av?.isFirstPerson
        ? 'surprised'
        : ctx.timeOfDay === 'twilight' || (ctx.drives?.energy ?? 0.7) < 0.35
          ? 'sleepy'
          : (ctx.drives?.loneliness ?? 0.25) > 0.6
            ? 'sad'
            : (av?.recentHugCount ?? 0) >= 2
              ? 'smug'
              : 'happy';
    const b = pickSynced('coplay_and_hug', hugMood, { grudgeScore: liveGrudge });
    applyBundle(b);
    if (!av?.active) {
      reply = sulky
        ? '...asking for a hug from behind the glass is cheating.'
        : '...step onto the disc with me if you want a real hug, okay?';
      forcedHandPose = 'hands_shy_fidget';
      forcedEmote = 'none';
    } else {
      forcedHandPose = 'hands_hug_embrace';
      forcedEmote = sulky ? 'none' : 'heart';
    }
    thought = av?.active ? 'stepping in for a warm disc hug' : 'flustered by a hug request';
  } else if (isObservationQuery && av?.active && av.isMiLookingAtUser) {
    strategy = 'share_observation';
    const b = pickSynced('coplay_and_hug', sulky ? 'annoyed' : av.isFirstPerson ? 'surprised' : 'curious');
    applyBundle(b);
    reply = sulky
      ? '...not looking at you. just checking the snow behind your boots.'
      : av.isFirstPerson && av.distanceToMi <= 2.4
        ? '...looking right at you, obviously. you are kind of close.'
        : '...looking at you, obviously.';
    thought = 'caught looking straight at your avatar';
  } else if (isFollowMePrompt && av?.active) {
    strategy = 'warm_reciprocate';
    applyBundle(pickSynced('coplay_and_hug', sulky ? 'annoyed' : 'neutral'));
    thought = 'walking alongside you across the disc';
  } else if (isSitWithMePrompt && av?.active) {
    strategy = 'warm_reciprocate';
    applyBundle(pickSynced('gazebo_bench', sulky ? 'annoyed' : 'happy'));
    carouselAction = { walkTo: 'bench', sitBench: true };
    thought = 'heading to the gazebo bench to sit together';
  } else if (isStayHerePrompt && av?.active) {
    strategy = 'quiet_presence';
    reply = sulky
      ? '...fine. i was going to stay right here anyway.'
      : '...okay. i will wait right here in the snow.';
    emo = sulky ? 'annoyed' : 'neutral';
    forcedPreset = sulky ? 'tsundere_avert' : 'soft_content';
    forcedHandPose = 'hands_rest';
    thought = 'waiting quietly on the disc while you explore';
  } else if (isLookAtMePrompt && av?.active) {
    strategy = 'curious_followup';
    applyBundle(
      pickSynced(
        'coplay_and_hug',
        sulky ? 'annoyed' : av.isFirstPerson || av.distanceToMi <= 1.5 ? 'surprised' : 'curious',
      ),
    );
    thought = 'turning to meet your eyes';
  } else if (isRecallDoodlePrompt && ctx.lastAutoDoodle) {
    const { label, canvas } = ctx.lastAutoDoodle;
    strategy = 'react_drawing';
    const grumpy = liveGrudge >= 0.4;
    reply = grumpy
      ? pickCarouselLine(
          [
            `...it's ${label} on the ${canvas}. don't stare too closely.`,
            `...just ${label} on the ${canvas}. hmph.`,
          ],
          seedHint,
        )
      : pickCarouselLine(
          [
            `...i sketched ${label} on the ${canvas}. want to look?`,
            `...oh, i drew ${label} over on the ${canvas}${nameTag}.`,
            `...it's ${label} on the ${canvas}. a little wobbly, maybe.`,
          ],
          seedHint,
        );
    emo = grumpy ? 'annoyed' : 'happy';
    forcedPreset = grumpy ? 'pouty_cheeks' : 'proud_puff';
    forcedHandPose = 'hands_hips_pout';
    forcedEmote = grumpy ? 'none' : 'sparkle';
    gesture = grumpy ? 'tilt' : 'hop';
    thought = `recalled autonomous doodle: ${label} on ${canvas}`;
  }
  // ---- Route 1: Name intro / recall ----
  else if (introducedName) {
    strategy = 'remember_name';
    emo = 'curious';
    forcedPreset = 'gentle_smile';
    cortex.storeHopfieldMemory(`my name is ${introducedName}`, {
      topic: `your name is ${introducedName}`,
      emotionTag: 'tender',
      landmark: safeFocus ?? 'disc',
      snippet: `your name is ${introducedName}`,
      rewardValence: 0.85,
    });
    reply = pickCarouselLine(
      [
        `...${introducedName}. okay. i'll remember.`,
        `${introducedName}. tucked it somewhere warm.`,
        `...hi, ${introducedName}. i won't forget it.`,
      ],
      seedHint,
    );
    thought = `remembered creator name "${introducedName}" in Hopfield memory`;
  } else if (asksOwnName) {
    strategy = 'remember_name';
    emo = knownName ? 'happy' : 'curious';
    forcedPreset = knownName ? 'gentle_smile' : 'curious_headtilt';
    reply = knownName
      ? pickCarouselLine(
          [
            `...${knownName.toLowerCase()}. i didn't forget.`,
            `it's ${knownName.toLowerCase()}. obviously.`,
            `...you're ${knownName.toLowerCase()}. kept it safe.`,
          ],
          seedHint,
        )
      : "...you didn't tell me yet. what should i call you?";
    thought = 'recalled name from working memory';
  }
  // ---- Route 2: Apology when sulky / grumpy ----
  else if (isApology) {
    const rec = miEmotionState.recordApology(Date.now());
    miBrainWorker.syncPulse({ externalGrudge: rec.remainingGrudge });
    strategy = 'apology_forgive';
    const wasGrumpy = sulky || rec.wasGrudging || ctx.recentTouch === 'poke';
    emo = rec.fullyForgiven ? 'happy' : 'curious';
    forcedPreset = wasGrumpy ? 'shy_avert' : 'soft_content';
    forcedSecondaryTint = wasGrumpy ? 'pouty_cheeks' : 'gentle_smile';
    forcedHandPose = 'hands_shy_fidget';
    forcedLingering = rec.fullyForgiven ? 'warm' : 'shy';
    reply = wasGrumpy
      ? pickCarouselLine(
          [
            '...fine. forgiven. mostly.',
            '...okay. truce. no more poking.',
            '...alright. i believe you. watch my cheeks though.',
            `...mm. okay${nameTag}. my pout is stepping down.`,
          ],
          seedHint,
        )
      : pickCarouselLine(
          [
            `...oh, it's okay${nameTag}. truly.`,
            '...mm, no worries. we are all good.',
            '...already forgiven. stay by the lantern.',
          ],
          seedHint,
        );
    thought = wasGrumpy
      ? `apology softened grudge (${rec.previousGrudge.toFixed(2)} -> ${rec.remainingGrudge.toFixed(2)})`
      : 'soft apology reassurance';
  }
  // ---- Route 2b: Mean / rude / insulting chat raises grudge immediately ----
  else if (detectUserOffenseSeverity(lower) !== null) {
    const severity = detectUserOffenseSeverity(lower)!;
    const off = miEmotionState.recordChatOffense(severity, Date.now());
    miBrainWorker.syncPulse({ externalGrudge: off.grudgeScore });
    yumiNet.nudgeDrive({ patience: Math.max(0.08, (ctx.drives?.energy ?? 0.65) - 0.35), warmth: 0.2 });
    strategy = 'quiet_presence';
    emo = 'annoyed';
    forcedPreset = off.acutePreset;
    forcedHandPose = off.handPose;
    forcedEmote = 'anger';
    forcedLingering = 'grudge';
    forcedHeartsAllowed = false;
    gesture = 'shrug';
    reply =
      severity === 'strong'
        ? pickCarouselLine(
            [
              '...hmph. okay, that actually stung. not looking at you right now.',
              '...fine. go stand over by the edge then.',
              '...really? saying that right to my face? i am mad at you.',
              '...my collar just went all the way up. say sorry first.',
            ],
            seedHint,
          )
        : severity === 'moderate'
          ? pickCarouselLine(
              [
                '...hey! that was rude. my pout is staying on.',
                '...hmph. mean words count as pokes too, you know.',
                '...unbelievable. not giving you a nice smile after that.',
                '...okay, now i am officially grumpy.',
              ],
              seedHint,
            )
          : pickCarouselLine(
              [
                '...hmph. hey, be nice.',
                '...well that wasn’t very sweet.',
                '...okay, tiny frown earned.',
                '...watch it, i remember grumpy things.',
              ],
              seedHint,
            );
    thought = `chat offense (${severity}) raised grudge (${off.previousGrudge.toFixed(2)} -> ${off.grudgeScore.toFixed(2)})`;
  }
  // ---- Route 3: Explicit observation, spatial, recent-event & live-mail queries ----
  else if (isMailContentQuery) {
    strategy = 'share_observation';
    const card = cs.activeMailCard ?? cs.mailArchive[cs.mailArchive.length - 1] ?? null;
    if (card) {
      emo = 'happy';
      forcedPreset = 'soft_content';
      const snippet = card.text.trim().slice(0, 72).toLowerCase();
      reply = `...it's from ${card.author.toLowerCase()}. it says "${snippet}${card.text.length > 72 ? '...' : ''}"`;
      carouselAction = { walkTo: 'mailbox', lookAt: 'mailbox', openLatestMail: !cs.activeMailCard };
    } else {
      emo = 'curious';
      forcedPreset = 'curious_headtilt';
      reply = '...the mailbox is quiet right now. no card open.';
    }
    thought = 'read live active !mail card';
  } else if (isRecentEventQuery) {
    strategy = 'share_observation';
    const latestEvt = liveRecentEvents[liveRecentEvents.length - 1] ?? null;
    if (latestEvt) {
      const cleanEvt = latestEvt
        .replace(/^\[|\]$/g, '')
        .replace(/\bMi\b/g, 'me')
        .replace(/\bYumi\b/gi, 'me')
        .replace(/^user\s+/i, 'you ')
        .toLowerCase();
      emo = sulky ? 'annoyed' : 'curious';
      forcedPreset = sulky ? 'pouty_cheeks' : 'curious_headtilt';
      reply = pickCarouselLine(
        [
          `...yeah, i saw that — ${cleanEvt}.`,
          `...i noticed. ${cleanEvt}.`,
          `...just watching: ${cleanEvt}.`,
        ],
        seedHint,
      );
    } else if (carouselSpinningNow) {
      emo = 'happy';
      forcedPreset = 'soft_content';
      reply = '...the little carousel is spinning right now. just listening until it stops.';
    } else if (cs.mirrorFallen) {
      emo = 'surprised';
      forcedPreset = 'curious_headtilt';
      reply = '...the mirror is lying flat on the snow over there.';
    } else if (cs.shellGame.phase === 'picking') {
      emo = 'smug';
      forcedPreset = 'smug_cat';
      reply = '...waiting for you to pick one of the three cups.';
    } else if (nearestObj) {
      emo = 'curious';
      forcedPreset = 'curious_headtilt';
      reply = `...pretty quiet right now. just hanging out near the ${nearestObj.canonicalName.toLowerCase()}.`;
    } else {
      applyBundle(pickSynced('chat_mood', 'neutral'));
    }
    thought = `live recent-event awareness (${latestEvt ?? 'calm disc'})`;
  } else if (isSpatialLocationQuery) {
    strategy = 'share_observation';
    emo = sulky ? 'annoyed' : 'curious';
    forcedPreset = sulky ? 'pouty_cheeks' : 'curious_headtilt';
    if (cs.era === 'white_void') {
      emo = 'sad';
      forcedPreset = 'lonely_wistful';
      reply = "...standing in the middle of nowhere. just white floor in every direction.";
    } else if (/\bbehind\s+you\b/.test(lower) && behindObj) {
      reply = `...the ${behindObj.canonicalName.toLowerCase()} is right behind me, about ${Math.max(1, Math.round(behindObj.distance))} steps back.`;
    } else if (/\bto\s+your\s+left\b/.test(lower) && leftObj) {
      reply = `...to my left is the ${leftObj.canonicalName.toLowerCase()}.`;
    } else if (/\bto\s+your\s+right\b/.test(lower) && rightObj) {
      reply = `...over to my right is the ${rightObj.canonicalName.toLowerCase()}.`;
    } else if (/\bin\s+front\s+of\s+you\b/.test(lower) && aheadObj) {
      reply = `...right in front of me is the ${aheadObj.canonicalName.toLowerCase()}.`;
    } else if (/\bholding\b/.test(lower)) {
      const carriedNow = carouselLiveRef.carriedObject;
      reply =
        carriedNow === 'ball'
          ? '...holding the white ball in both hands. heavier than it looks.'
          : carriedNow === 'block'
            ? '...carrying a halftone block. my arms feel it.'
            : carriedNow === 'lantern'
              ? '...carrying the warm amber lantern.'
              : carriedNow === 'watering_can'
                ? '...holding the little watering can.'
                : heldPropNow && heldPropNow !== 'none'
                  ? `...i'm holding the ${heldPropNow.replace(/_/g, ' ')}.`
                  : cs.activeMailCard
                    ? `...holding a postcard from ${cs.activeMailCard.author.toLowerCase()}.`
                    : '...my mittens are empty right now.';
    } else if (isSittingNow) {
      reply = '...sitting quietly on the gazebo bench, resting my feet.';
    } else if (isDrawingNow) {
      reply = '...sketching a little bit on the canvas right now.';
    } else if (isNappingNow) {
      emo = 'sleepy';
      forcedPreset = 'sleepy_heavy';
      reply = '...half-asleep right here on the disc.';
    } else if (carouselSpinningNow) {
      reply = `...listening to the carousel turn${nearestObj ? `, right near the ${nearestObj.canonicalName.toLowerCase()}` : ''}.`;
    } else if (nearestObj) {
      const steps = Math.max(1, Math.round(nearestObj.distance));
      const extras: string[] = [];
      if (cs.mirrorFallen) extras.push('the mirror is tipped over');
      if (cs.era === 'ep12_winter') extras.push('the snow is falling softly');
      if (cameraVeryClose) extras.push('and you are zoomed pretty close');
      const tail = extras.length > 0 ? ` ${extras[0]}.` : '';
      reply = `...standing near the ${nearestObj.canonicalName.toLowerCase()} (${nearestObj.relativeDir}, ~${steps} ${steps === 1 ? 'step' : 'steps'} away).${tail}`;
    } else {
      reply = '...right here on the floating disc with you.';
    }
    thought = `live 3D egocentric spatial awareness (nearest=${nearestObj?.id ?? 'none'})`;
  } else if (isObservationQuery) {
    strategy = 'share_observation';
    if (cs.era === 'white_void') {
      applyBundle(pickSynced('snow_and_edge', 'sad'));
      reply = pickCarouselLine(
        ["there's nothing here.", '...just white. everywhere.', 'only the empty floor.'],
        seedHint,
      );
    } else if (butterfliesPresent && ctx.butterflyOnMi) {
      applyBundle(pickSynced('butterflies', 'surprised'));
    } else if (cameraVeryClose) {
      emo = 'curious';
      forcedPreset = 'shy_avert';
      reply = '...mostly your face, since you zoomed in so close.';
    } else if (ctx.hasDrawing && ctx.drawingSummary) {
      applyBundle(pickSynced('easel_sketch', 'curious'));
      reply = `...still looking at ${ctx.drawingSummary.toLowerCase()}. it feels soft.`;
    } else if (carouselSpinningNow) {
      emo = 'happy';
      forcedPreset = 'soft_content';
      reply = '...watching the little red-and-white carousel turn until it stops.';
    } else if (cs.mirrorFallen) {
      emo = 'curious';
      forcedPreset = 'curious_headtilt';
      reply = '...looking at the mirror lying flat in the snow.';
    } else if (safeFocus || aheadObj || nearestObj) {
      const targetName = (
        safeFocus ??
        aheadObj?.canonicalName ??
        nearestObj?.canonicalName ??
        'disc'
      )
        .toLowerCase()
        .replace(/^the\s+/, '');
      emo = 'curious';
      forcedPreset = 'curious_headtilt';
      reply = pickCarouselLine(
        [
          `...the ${targetName}. just watching it.`,
          `looking at the ${targetName}${!safeFocus && aheadObj ? ' right in front of me' : ''}.`,
          `...keeping an eye on the ${targetName}${nameTag}.`,
        ],
        seedHint,
      );
    } else {
      const b = pickSynced(
        cs.era === 'ep12_winter' ? 'snow_and_edge' : 'lantern',
        sulky ? 'annoyed' : 'curious',
      );
      applyBundle(b);
    }
    thought = `grounded observation on ${cs.era} disc (ahead=${aheadObj?.id ?? 'none'})`;
  }
  // ---- Route 3b: Contextual Action + Conversation Continuity (e.g. "look behind you, you can play the carousel so it won't be quiet") ----
  else if (
    /\bcarousel\b/.test(lower) &&
    (/\b(quiet|silence|silent|lonely|behind|music|play|wind|spin|song|sound)\b/.test(lower) ||
      /\b(quiet|silence|silent|lonely)\b/.test(`${lastUserTurn?.text ?? ''} ${lastYumiTurn?.text ?? ''}`.toLowerCase()))
  ) {
    strategy = 'share_observation';
    const wantsStop = /\b(stop|pause|turn\s+off|quiet\s+down|enough)\b/.test(lower);
    if (wantsStop && carouselSpinningNow) {
      emo = 'neutral';
      forcedPreset = 'soft_content';
      reply = pickCarouselLine(
        [
          '...okay, stopping the carousel. back to the soft quiet.',
          '...alright, letting the little horses rest for a bit.',
        ],
        seedHint,
      );
      carouselAction = { walkTo: 'carousel', lookAt: 'carousel' };
    } else if (!carouselSpinningNow) {
      emo = 'happy';
      forcedPreset = 'gentle_smile';
      forcedSecondaryTint = 'soft_content';
      gesture = 'hop';
      const mentionedBehind = /\bbehind\b/.test(lower);
      const mentionedQuiet = /\b(quiet|silence|silent|lonely)\b/.test(
        `${lower} ${lastUserTurn?.text ?? ''} ${lastYumiTurn?.text ?? ''}`.toLowerCase(),
      );
      reply =
        mentionedBehind && mentionedQuiet
          ? pickCarouselLine(
              [
                "...oh, you're right — it's right behind me. let me wind the carousel so it isn't so quiet.",
                "...glancing behind me... oh, good idea. i'll wind the little carousel to break the silence.",
                "...oh! right behind me. winding it up now—much nicer than silence.",
              ],
              seedHint,
            )
          : mentionedQuiet
            ? pickCarouselLine(
                [
                  "...good idea. winding the carousel so this disc isn't so quiet.",
                  "...yeah, the little waltz helps when it gets too silent. winding it now.",
                ],
                seedHint,
              )
            : pickCarouselLine(
                [
                  '...heading right over to wind the carousel for us.',
                  '...okay, winding the little carousel now. listen.',
                ],
                seedHint,
              );
      carouselAction = { walkTo: 'carousel', lookAt: 'carousel', windCarousel: true };
    } else {
      emo = 'happy';
      forcedPreset = 'soft_content';
      reply = "...it's already spinning right behind me. i like listening while it turns.";
      carouselAction = { lookAt: 'carousel' };
    }
    thought = 'contextual silence + carousel continuity action';
  }
  // ---- Route 4: Feeling query ("how do you feel?") — synced 1:1 with Brain Observatory! ----
  else if (isFeelingQuery) {
    strategy = 'answer_feeling';
    if (sulky || ctx.recentTouch === 'poke' || brainDomEmotion === 'pouty' || brainDomEmotion === 'sulky') {
      applyBundle(pickSynced('chat_mood', 'annoyed'));
      thought = `grudge/brain continuity (${brainDomEmotion}, pokes=${livePokeCount})`;
    } else if (cs.era === 'white_void' || brainDomEmotion === 'lonely' || brainDomEmotion === 'wistful' || (ctx.drives?.loneliness ?? 0.25) > 0.58) {
      applyBundle(pickSynced('chat_mood', 'sad'));
      thought = `brain observatory loneliness sync (${brainDomEmotion})`;
    } else if ((ctx.drives?.energy ?? 0.7) < 0.35 || cs.era === 'twilight' || brainDomEmotion === 'sleepy_drowsy') {
      applyBundle(pickSynced('chat_mood', 'sleepy'));
    } else if (brainDomEmotion === 'smug' || brainDomEmotion === 'mischievous' || dominantExpert === 'mischievous') {
      applyBundle(pickSynced('chat_mood', 'smug'));
    } else if (brainDomEmotion === 'happy' || brainDomEmotion === 'cozy' || dominantExpert === 'tender' || ctx.recentTouch === 'caress') {
      applyBundle(pickSynced('chat_mood', 'happy'));
    } else {
      applyBundle(pickSynced('chat_mood', 'curious'));
    }
    thought = `feeling query synced with brain (${brainDomEmotion}, expert=${dominantExpert})`;
  }
  // ---- Route 4a: True Multi-Turn Conversational Continuity ("why?", "tell me more", "really?", "yes/no") ----
  else if (isShortFollowUp && (lastYumiTurn || ctx.recentTopic)) {
    strategy = 'curious_followup';
    const prevContext = `${lastYumiTurn?.text ?? ''} ${lastUserTurn?.text ?? ''} ${ctx.recentTopic ?? ''}`.toLowerCase();
    const isNo = /^(?:no|nope|nah)\b/.test(lower);
    const isYes = /^(?:yes|yeah|yep|sure|okay|ok|mhm|same|me\s+too)\b/.test(lower);
    if (/\bmirror|reflection|copying|glass|fallen\b/.test(prevContext)) {
      emo = sulky ? 'annoyed' : 'curious';
      forcedPreset = 'curious_headtilt';
      reply = isNo
        ? "...fair enough. i still don't trust how fast it copies my blinks."
        : cs.mirrorFallen
          ? "...it tipped right onto the snow. kinda peaceful not being stared back at."
          : "...because every time i tilt my hat, the other me copies it instantly. weird, right?";
    } else if (/\bcarousel|waltz|music|horse|spin|stops\b/.test(prevContext)) {
      emo = 'happy';
      forcedPreset = 'soft_content';
      reply = isYes
        ? "...good. i like listening while the little waltz slows down at the end."
        : "...the spring unwinds so slowly right before it stops. that's my favorite part.";
    } else if (/\bcup|shell|cheat|levitat|peek\b/.test(prevContext)) {
      emo = 'smug';
      forcedPreset = 'smug_cat';
      reply = isNo
        ? "...see? i knew you couldn't prove anything."
        : "...okay, maybe i nudged the middle cup a tiny bit. only because you were staring so hard.";
    } else if (/\bblock|stack|tower|bonk\b/.test(prevContext)) {
      emo = 'annoyed';
      forcedPreset = 'pouty_cheeks';
      reply = "...they act all innocent and stacked, then topple right onto my head.";
    } else if (/\bsnow|winter|cold|footprint|edge|white\b/.test(prevContext)) {
      emo = cs.era === 'white_void' ? 'sad' : 'curious';
      forcedPreset = cs.era === 'white_void' ? 'lonely_wistful' : 'soft_content';
      reply = "...the footprints stay behind us in the snow for a bit. makes the disc feel less empty.";
    } else if (/\blantern|amber|warm|dark|twilight\b/.test(prevContext)) {
      emo = 'happy';
      forcedPreset = 'soft_content';
      reply = "...it keeps a warm circle of amber even when the sky goes quiet and dark.";
    } else if (/\bflower|crayon|garden|petal\b/.test(prevContext)) {
      emo = 'happy';
      forcedPreset = 'soft_content';
      reply = "...because they're drawn in crayon, the winter snow can't wilt them.";
    } else if (/\beasel|draw|sketch|doodle|ink|canvas\b/.test(prevContext)) {
      emo = 'curious';
      forcedPreset = 'curious_headtilt';
      reply = isYes
        ? "...yay. pick up a pen whenever you want and draw next to mine."
        : "...black ink looks clearest against white paper. i like seeing what you draw.";
    } else if (/\bmail|letter|postcard|mailbox\b/.test(prevContext)) {
      emo = 'happy';
      forcedPreset = 'soft_content';
      reply = "...getting letters from outside makes this little disc feel connected to somewhere.";
    } else if (/\btic\s*tac\s*toe|grid|x\s+and\s+o\b/.test(prevContext)) {
      emo = 'smug';
      forcedPreset = 'smug_cat';
      reply = "...drawing an extra o outside the grid is just creative strategy, obviously.";
    } else if (/\bball|roll|kick\b/.test(prevContext)) {
      emo = 'curious';
      forcedPreset = 'soft_content';
      reply = "...it rolls almost to the edge of the disc and always bounces back in.";
    } else if (/\blonely|alone|sad|quiet|miss\b/.test(prevContext) || brainDomEmotion === 'lonely') {
      emo = 'sad';
      forcedPreset = 'lonely_wistful';
      reply = isYes
        ? "...thanks for staying a little longer. it helps."
        : "...it just gets really quiet on this disc between visits. glad you're here now.";
    } else if (/\bpoke|cheek|grudge|mad|huffy|pout\b/.test(prevContext) || sulky) {
      emo = 'annoyed';
      forcedPreset = 'pouty_cheeks';
      reply = "...because you poked my cheeks! i don't forget that fast.";
    } else {
      emo = 'curious';
      forcedPreset = 'curious_headtilt';
      reply = isYes
        ? "...mm, thought so. glad we're on the same page."
        : isNo
          ? "...oh, alright then. tell me how you see it?"
          : "...just thinking out loud from what we were talking about. want to go look together?";
    }
    thought = `multi-turn follow-up continuing previous topic`;
  }
  // ---- Route 4b: Explicit Choice Questions ("winter or summer?", "day or night?") ----
  else if (!sulky && extractChoiceOptions(lower) && !/\b(cup|cups|shell|tic\s*tac\s*toe|mirror)\b/.test(lower)) {
    const [optA, optB] = extractChoiceOptions(lower)!;
    const pickFirst =
      /\b(snow|winter|night|twilight|quiet|warm|tea|draw|music|carousel|lantern|cat|moon|stars)\b/.test(optA) ||
      seedHint % 2 === 0;
    const chosen = pickFirst ? optA : optB;
    const other = pickFirst ? optB : optA;
    strategy = 'curious_followup';
    applyBundle(pickSynced('chat_mood', dominantExpert === 'mischievous' ? 'smug' : 'curious'));
    reply = pickCarouselLine(
      [
        `...hmm. ${chosen}, definitely. ${other} is alright too, though.`,
        `...probably ${chosen}. fits this quiet disc better.`,
        `...i'd pick ${chosen}${nameTag}. what about you?`,
      ],
      seedHint,
    );
    thought = `reasoned choice between "${optA}" and "${optB}"`;
  }
  // ---- Route 5: Canonical Project Carousel Topics (Ep 1–12) ----
  // 5a. White Void (Ep 7)
  else if (cs.era === 'white_void' && !/\b(hi|hey|hello|bye|goodnight|name|who|sad|lonely|tired|cute|love)\b/.test(lower)) {
    strategy = 'quiet_presence';
    applyBundle(pickSynced('snow_and_edge', 'sad'));
    carouselAction = { walkTo: 'center' };
    thought = 'ep 7 white void solitude state';
  }
  // 5b. Ep 11 Mirror Test (aware of live mirrorFallen state!)
  else if (/\b(mirror|reflection|copying|look\s+at\s+yourself|that(?:'s| is)\s+you|staring\s+back)\b/.test(lower)) {
    strategy = 'share_observation';
    const mirrorMood: CarouselDialogueMood = sulky
      ? 'annoyed'
      : cs.mirrorFallen
        ? 'surprised'
        : cs.mirrorInspectSeq >= 3
          ? dominantExpert === 'mischievous'
            ? 'smug'
            : 'happy'
          : 'curious';
    applyBundle(pickSynced('mirror', mirrorMood));
    if (cs.mirrorFallen) {
      reply = pickCarouselLine(
        [
          '...it fell flat on the snow over there. tap it if you want it back up.',
          '...the mirror tipped over. at least it stopped copying me for a minute.',
        ],
        seedHint,
      );
    }
    carouselAction = { walkTo: 'mirror', lookAt: 'mirror', bumpMirror: true };
    thought = `ep 11 mirror test (inspections=${cs.mirrorInspectSeq + 1}, fallen=${cs.mirrorFallen})`;
  }
  // 5c. Ep 10 & Short "Cheater" 3-Cup Shell Game
  else if (/\b(cups?|shell\s*game|cheater|cheating|cheat|peeked|under\s+the\s+cup|shuffle)\b/.test(lower)) {
    strategy = 'playful_tease';
    const accused = /\b(cheat|cheater|cheating|peek|floated|levitat|caught|liar)\b/.test(lower);
    if (accused) {
      applyBundle(pickSynced('shell_cups', 'surprised'));
      carouselAction = { walkTo: 'shell_cups', lookAt: 'shell_cups', triggerDizzy: true };
      thought = 'caught cheating at the 3-cup shell game (dizzy stars!)';
    } else {
      applyBundle(pickSynced('shell_cups', sulky ? 'annoyed' : 'smug'));
      if (!sulky) {
        emo = 'smug';
        forcedPreset = 'smug_cat';
        forcedHandPose = 'hands_scheming_rub';
      }
      carouselAction = { walkTo: 'shell_cups', lookAt: 'shell_cups', shuffleCups: true };
      thought = 'starting ep 10 three-cup shell game';
    }
  }
  // 5d-0. Explicit Put Down / Drop / Throw Whatever Yumi Is Carrying!
  else if (
    /\b(put\s+(?:it|that|the\s+(?:ball|block|lantern))\s+down|set\s+(?:it|that|the\s+(?:ball|block|lantern))\s+down|drop\s+(?:it|that|the\s+(?:ball|block|lantern))|let\s+go)\b/.test(
      lower,
    )
  ) {
    strategy = 'quiet_presence';
    if (carouselLiveRef.carriedObject !== 'none' || ws.portableLanternCarried) {
      emo = 'neutral';
      forcedPreset = 'soft_content';
      reply = pickCarouselLine(
        ['...setting it down gently. oof, my arms.', '...okay. back onto the snow it goes.', '...putting it down right here.'],
        seedHint,
      );
      carouselAction = { dropCarried: true };
    } else {
      emo = 'curious';
      forcedPreset = 'curious_headtilt';
      reply = '...my hands are already empty though.';
    }
    thought = 'physical drop / set-down command';
  }
  // 5d. Ep 1–3 The Ball (supports lift/carry, throw/toss, AND kick/roll!)
  else if (/\b(ball|kick|roll|bounce)\b/.test(lower)) {
    const wantsLift = /\b(pick\s+up|lift|carry|hold|grab|bring|scoop)\b/.test(lower);
    const wantsThrow = /\b(throw|toss|fling|yeet|chuck)\b/.test(lower);
    strategy = 'playful_tease';
    if (wantsThrow) {
      applyBundle(pickSynced('ball', sulky ? 'annoyed' : 'happy'));
      reply = pickCarouselLine(
        ['...hup! throwing the ball!', '...here it goes— catch!', '...heaving it across the disc.'],
        seedHint,
      );
      carouselAction = { walkTo: 'ball', lookAt: 'ball', throwCarried: true, pickUpObject: 'ball' };
      thought = 'physically throwing the halftone ball';
    } else if (wantsLift) {
      applyBundle(pickSynced('ball', sulky ? 'annoyed' : 'happy'));
      reply = pickCarouselLine(
        ['...oof, got it. cradling the ball in both hands.', '...picked up the ball. want me to throw it?', '...holding the ball. rounder and heavier up close.'],
        seedHint,
      );
      carouselAction = { walkTo: 'ball', lookAt: 'ball', pickUpObject: 'ball' };
      thought = 'physically lifting & carrying the halftone ball';
    } else {
      applyBundle(pickSynced('ball', sulky ? 'annoyed' : dominantExpert === 'mischievous' ? 'smug' : 'happy'));
      carouselAction = { walkTo: 'ball', lookAt: 'ball', kickBall: true };
      thought = 'interacting with canonical grey ball';
    }
  }
  // 5e. Ep 2–3 Mean Wooden Blocks (supports lift/carry, throw/toss, knock over, AND re-stack!)
  else if (/\b(blocks?|stack|tower|cubes?)\b/.test(lower)) {
    const wantsLift = /\b(pick\s+up|lift|carry|hold|grab|bring)\b/.test(lower);
    const wantsThrow = /\b(throw|toss|fling|chuck)\b/.test(lower);
    const wantsTopple = /\b(knock|topple|push|kick|tip|break)\b/.test(lower);
    const wantsRestack = /\b(re-?stack|stack\s+(?:them|the\s+blocks|back)|fix|tidy|build)\b/.test(lower);
    strategy = 'share_observation';
    if (wantsThrow) {
      applyBundle(pickSynced('blocks', 'smug'));
      reply = pickCarouselLine(
        ['...heavy block incoming. watch your toes.', '...hup! tossing this mean cube away.'],
        seedHint,
      );
      carouselAction = { walkTo: 'blocks', lookAt: 'blocks', throwCarried: true, pickUpObject: 'block' };
      thought = 'physically lifting & tossing a halftone block';
    } else if (wantsLift) {
      applyBundle(pickSynced('blocks', 'curious'));
      reply = pickCarouselLine(
        ['...oof. lifted a block. definitely heavy.', '...got one in both hands. where should i put it?', '...carrying a halftone cube. hope it behaves.'],
        seedHint,
      );
      carouselAction = { walkTo: 'blocks', lookAt: 'blocks', pickUpObject: 'block' };
      thought = 'physically lifting & carrying a heavy halftone block';
    } else if (wantsTopple) {
      applyBundle(pickSynced('blocks', 'annoyed'));
      reply = '...knocks them right over. they started it.';
      carouselAction = { walkTo: 'blocks', lookAt: 'blocks', toppleBlocks: true };
      thought = 'toppling the halftone block tower';
    } else if (wantsRestack) {
      applyBundle(pickSynced('blocks', 'happy'));
      reply = '...stacking them back up carefully. one, two, three.';
      carouselAction = { walkTo: 'blocks', lookAt: 'blocks', restackBlocks: true };
      thought = 're-stacking the halftone blocks';
    } else {
      applyBundle(pickSynced('blocks', sulky || Math.random() < 0.45 ? 'annoyed' : 'curious'));
      carouselAction = { walkTo: 'blocks', lookAt: 'blocks' };
      thought = 'ep 2-3 wooden blocks skepticism';
    }
  }
  // 5f. Ep 6 Mini Carousel Music Box (aware if already spinning!)
  else if (/\b(carousel|music|waltz|song|wind\s+it|spin)\b/.test(lower)) {
    strategy = 'warm_reciprocate';
    applyBundle(pickSynced('carousel', sulky ? 'annoyed' : 'happy'));
    if (carouselSpinningNow && /\b(is\s+it|already|spinning|playing|listen)\b/.test(lower)) {
      reply = '...yeah, it is spinning right now. listen to the little waltz until it stops.';
      carouselAction = { walkTo: 'carousel', lookAt: 'carousel' };
    } else {
      carouselAction = { walkTo: 'carousel', lookAt: 'carousel', windCarousel: true };
    }
    thought = `ep 6 mini carousel music box (spinning=${carouselSpinningNow})`;
  }
  // 5g. Ep 6 Ground Tic-Tac-Toe
  else if (/\b(tic\s*tac\s*toe|tictactoe|grid|x\s+and\s+o|noughts)\b/.test(lower)) {
    strategy = 'playful_tease';
    applyBundle(pickSynced('tictactoe', sulky ? 'annoyed' : dominantExpert === 'mischievous' ? 'smug' : 'curious'));
    carouselAction = { walkTo: 'tictactoe', lookAt: 'tictactoe' };
    thought = 'ep 6 ground ink tic-tac-toe';
  }
  // 5h. Ep 12 Winter Snow & Footprints
  else if (/\b(snow|snowing|winter|cold|footprints?|tracks?|flakes?|weather)\b/.test(lower)) {
    strategy = 'comment_weather';
    if (cs.era === 'ep12_winter') {
      applyBundle(pickSynced('snow_and_edge', sulky ? 'annoyed' : dominantExpert === 'tender' ? 'happy' : 'curious'));
    } else {
      applyBundle(pickSynced('snow_and_edge', 'neutral'));
      reply = pickCarouselLine(
        ['...no snow right now. just crisp white paper.', '...only snows when winter rolls back in.'],
        seedHint,
      );
    }
    thought = 'ep 12 winter snow & footprints observation';
  }
  // 5i. Ep 12 Halftone Pine Tree & Pinned Notes
  else if (/\b(pine|tree|notes?|tags?|pinned|branches?)\b/.test(lower)) {
    strategy = 'share_observation';
    applyBundle(pickSynced('pine_tree', sulky ? 'annoyed' : 'happy'));
    carouselAction = { walkTo: 'pine_tree', lookAt: 'pine_tree' };
    thought = `ep 12 winter pine tree (${cs.treeNotes.length} notes)`;
  }
  // 5j. Ep 10–12 Warm Amber Lantern (supports physical lifting & carrying!)
  else if (/\b(lantern|lamp|light|amber|glow|dark|twilight|night)\b/.test(lower)) {
    const wantsCarry = /\b(pick\s+up|lift|carry|hold|bring|take)\b/.test(lower);
    strategy = 'warm_reciprocate';
    applyBundle(pickSynced('lantern', sulky ? 'annoyed' : cs.era === 'twilight' ? 'sleepy' : 'happy'));
    if (wantsCarry) {
      reply = pickCarouselLine(
        ['...lifted the lantern. warm right against my cloak.', '...carrying the amber lantern with me now.'],
        seedHint,
      );
      carouselAction = { walkTo: 'lantern', lookAt: 'lantern', pickUpObject: 'lantern' };
    } else {
      carouselAction = { walkTo: 'lantern', lookAt: 'lantern' };
    }
    thought = 'ep 10-12 warm amber lantern';
  }
  // 5k. Ep 9 Anonymous Mixed-Media Crayon Flowers (ZERO flower names! Supports real watering can lift & pour!)
  else if (/\b(flowers?|garden|crayon|petals?|bloom|plant|water(?:ing)?)\b/.test(lower)) {
    const wantsWater = /\b(water|watering|pour|can)\b/.test(lower);
    strategy = 'share_observation';
    applyBundle(pickSynced('garden', sulky ? 'annoyed' : 'happy'));
    if (wantsWater) {
      reply = pickCarouselLine(
        ['...picking up the watering can. giving the crayon petals a drink.', '...pouring a little water over the garden.'],
        seedHint,
      );
      carouselAction = { walkTo: 'garden', lookAt: 'garden', pickUpObject: 'watering_can' };
    } else {
      carouselAction = { walkTo: 'garden', lookAt: 'garden' };
    }
    thought = `ep 9 anonymous crayon garden (${cs.viewerFlowers.length} flowers)`;
  }
  // 5l. Ep 5 Ink Easel & Live Sketches
  else if (/\b(easel|draw|drawing|sketch|paint|canvas|art|spirals?|doodle)\b/.test(lower)) {
    strategy = 'react_drawing';
    applyBundle(pickSynced('easel_sketch', sulky ? 'annoyed' : ctx.hasDrawing ? 'happy' : 'curious'));
    if (ctx.hasDrawing && ctx.drawingSummary && !sulky) {
      reply = `...i like your ${ctx.drawingSummary.toLowerCase()}. want to add a little more?`;
    }
    carouselAction = { walkTo: 'easel', lookAt: 'easel' };
    thought = 'ep 5 black-ink easel painting';
  }
  // 5m. Ep 4 `!mail` Postcards & Mailbox
  else if (/\b(mail|mailbox|letter|letters|postcard|postbox|received\s+viewer\s+mail)\b/.test(lower)) {
    strategy = 'warm_reciprocate';
    const isFreshDelivery = lower.includes('received viewer mail');
    applyBundle(pickSynced('mailbox', isFreshDelivery ? 'happy' : sulky ? 'annoyed' : 'curious'));
    carouselAction = { walkTo: 'mailbox', lookAt: 'mailbox', openLatestMail: !isFreshDelivery };
    thought = 'ep 4 viewer !mail postcard';
  }
  // 5n. Ep 10 Gazebo & Bench
  else if (/\b(gazebo|bench|sit|rest|seat)\b/.test(lower)) {
    strategy = 'quiet_presence';
    applyBundle(pickSynced('gazebo_bench', sulky ? 'annoyed' : (ctx.drives?.energy ?? 0.7) < 0.4 ? 'sleepy' : 'neutral'));
    carouselAction = { walkTo: 'bench', sitBench: true };
    thought = 'ep 10-12 halftone gazebo bench';
  }
  // 5o. Ep 7–12 Plum Sun Hat
  else if (/\b(hat|sun\s*hat|ribbon|plum|brim|bow|cloak|outfit)\b/.test(lower)) {
    strategy = 'warm_reciprocate';
    applyBundle(pickSynced('hat_and_style', sulky ? 'annoyed' : cs.yumiWearHat ? 'happy' : 'curious'));
    thought = 'ep 7-12 plum sun hat remark';
  }
  // 5p. 3 Halftone Butterflies (STRICTLY gated by butterfliesPresent!)
  else if (/\b(butterfl(?:y|ies)|wings?|moths?|net)\b/.test(lower)) {
    strategy = 'share_observation';
    if (butterfliesPresent) {
      applyBundle(pickSynced('butterflies', sulky ? 'annoyed' : 'curious'));
    } else {
      applyBundle(pickSynced('snow_and_edge', 'neutral'));
      reply = '...none fluttering around right now. just quiet air.';
    }
    thought = 'halftone butterflies observation';
  }
  // 5q. Counting / Inventory of the Disc
  else if (isCountQuery) {
    strategy = 'share_observation';
    emo = 'curious';
    forcedPreset = 'curious_headtilt';
    const fl = cs.viewerFlowers.length;
    const notes = cs.treeNotes.length;
    const mailCount = cs.mailArchive.length;
    reply = pickCarouselLine(
      [
        `...${fl} crayon flowers, ${notes} pine notes, ${mailCount} letters, three cups, one ball.`,
        '...one mirror, one carousel, one lantern, one easel. counted every single one.',
      ],
      seedHint,
    );
    thought = 'literal counting by observer expert';
  }
  // 5q2. Direct Expression Performance ("blep", "wink", "pout", "be proud", "giggle", "look shy", "starry eyes", "gloomy", "smug")
  else if (/\b(blep|stick\s+out\s+your\s+tongue|tongue\s+out|funny\s+face|silly\s+face)\b/.test(lower)) {
    strategy = 'playful_tease';
    emo = 'smug';
    forcedPreset = 'cheeky_blep';
    forcedHandPose = 'hands_scheming_rub';
    forcedEmote = 'sparkle';
    forcedLingering = 'playful';
    gesture = 'hop';
    reply = pickCarouselLine(
      [
        '...blep. happy now?',
        '...mlem. okay, don’t stare too long.',
        '...tiny cheeky blep, delivered.',
        '...heh—blep. pretend you didn’t see that.',
      ],
      seedHint,
    );
    thought = 'performing cheeky blep on request';
  } else if (/\b(wink(?:\s+at\s+me)?|give\s+me\s+a\s+wink)\b/.test(lower)) {
    strategy = 'playful_tease';
    emo = 'happy';
    forcedPreset = 'teasing_wink';
    forcedHandPose = 'hands_wave_greet';
    forcedEmote = 'sparkle';
    forcedLingering = 'playful';
    gesture = 'tilt';
    reply = pickCarouselLine(
      [
        '...wink. smooth, right?',
        '...one crisp wink, just for you.',
        '...heh. did i nail the wink?',
      ],
      seedHint,
    );
    thought = 'performing playful wink on request';
  } else if (/\b(giggle|laugh(?:\s+for\s+me)?|smile(?:\s+for\s+me)?|happy\s+face)\b/.test(lower) && !sulky) {
    strategy = 'warm_reciprocate';
    emo = 'happy';
    forcedPreset = /\b(giggle|laugh)\b/.test(lower) ? 'giggling_squint' : 'beaming_joy';
    forcedHandPose = 'hands_happy_clap';
    forcedEmote = 'sparkle';
    forcedLingering = 'warm';
    gesture = 'hop';
    reply = /\b(giggle|laugh)\b/.test(lower)
      ? pickCarouselLine(
          [
            '...hehehe. okay, that actually made me giggle.',
            '...pfft—hehe. you caught a real laugh.',
            '...hehe... my cheeks feel all warm now.',
          ],
          seedHint,
        )
      : pickCarouselLine(
          [
            '...there. my brightest smile, just for you.',
            '...smiling big right now. see?',
            '...hard not to smile when you ask nicely.',
          ],
          seedHint,
        );
    thought = 'performing joyful giggle / smile on request';
  } else if (/\b(be\s+proud|act\s+proud|proud\s+face|proud\s+puff)\b/.test(lower)) {
    strategy = 'playful_tease';
    emo = 'happy';
    forcedPreset = 'proud_puff';
    forcedHandPose = 'hands_hips_pout';
    forcedEmote = 'sparkle';
    forcedLingering = 'playful';
    gesture = 'hop';
    reply = pickCarouselLine(
      [
        '...hm-hmm! chin up, cloak straight, very proud.',
        '...proud tiny puff engaged. admire me.',
        '...look at this posture. ten out of ten.',
      ],
      seedHint,
    );
    thought = 'performing proud puff on request';
  } else if (/\b(make\s+a\s+pout|pout(?:\s+for\s+me)?|pouty\s+face|grumpy\s+face)\b/.test(lower)) {
    strategy = 'playful_tease';
    emo = 'annoyed';
    forcedPreset = 'pouty_cheeks';
    forcedHandPose = 'hands_hips_pout';
    forcedEmote = 'none';
    forcedLingering = 'playful';
    gesture = 'shrug';
    reply = pickCarouselLine(
      [
        '...hmph. cheeks officially puffed. satisfied?',
        '...pouting on command—very serious business.',
        '...mrmph. only pretending to be grumpy.',
      ],
      seedHint,
    );
    thought = 'performing playful pout on request';
  } else if (/\b(look\s+shy|act\s+shy|blush(?:\s+for\s+me)?|be\s+shy|embarrassed\s+face)\b/.test(lower)) {
    strategy = 'shy_deflect';
    emo = 'curious';
    forcedPreset = 'flustered_blush';
    forcedHandPose = 'hands_embarrassed_peek';
    forcedEmote = 'none';
    forcedLingering = 'shy';
    gesture = 'tilt';
    reply = pickCarouselLine(
      [
        '...h-hey, asking me to blush makes it happen for real.',
        '...peeking over my mittens... don’t stare.',
        '...m-mm... cheeks immediately got warm.',
      ],
      seedHint,
    );
    thought = 'performing bashful blush on request';
  } else if (/\b(starry\s+eyes|look\s+amazed|amazed\s+face|sparkle\s+eyes)\b/.test(lower)) {
    strategy = 'share_observation';
    emo = 'surprised';
    forcedPreset = 'fascinated_sparkle';
    forcedHandPose = 'hands_happy_clap';
    forcedEmote = 'sparkle';
    forcedLingering = 'curious';
    gesture = 'hop';
    reply = pickCarouselLine(
      [
        '...woah! full starry-eye mode activated.',
        '...everything looks twice as shiny like this.',
        '...sparkling wide open—look!',
      ],
      seedHint,
    );
    thought = 'performing starry fascinated_sparkle on request';
  } else if (/\b(gloomy\s+face|sad\s+face|look\s+gloomy)\b/.test(lower)) {
    strategy = 'quiet_presence';
    emo = 'sad';
    forcedPreset = 'gloomy_shadow';
    forcedHandPose = 'hands_wistful_clutch';
    forcedEmote = 'none';
    forcedLingering = 'wistful';
    gesture = 'tilt';
    reply = pickCarouselLine(
      [
        '...turning on the dramatic little gloom cloud. sigh.',
        '...instant rainy-forehead mood. okay, cheer me up now.',
      ],
      seedHint,
    );
    thought = 'performing gloomy_shadow on request';
  } else if (/\b(smug|smirk|grin|cheeky|show\s+me\s+your\s+smug|mischievous)\b/.test(lower)) {
    strategy = 'playful_tease';
    applyBundle(pickSynced('chat_mood', 'smug'));
    emo = 'smug';
    forcedPreset = Math.random() < 0.5 ? 'smug_cat' : 'scheming_grin';
    forcedHandPose = 'hands_scheming_rub';
    forcedEmote = 'sparkle';
    forcedLingering = 'playful';
    reply = pickCarouselLine(
      [
        '...heh. caught my smug face, huh?',
        '...smug? me? purely innocent, i swear.',
        '...watch closely. tiny grin engaged.',
        '...hehe. you asked for the smug look.',
      ],
      seedHint,
    );
    thought = 'showing cheeky smug grin on request';
  }
  // 5q3. Genuine Warmth: Compliments, Praise, Love, Miss-You & Reassurance (builds real Emotional Bond!)
  else if (detectUserWarmthKind(lower) !== null) {
    const warmKind = detectUserWarmthKind(lower)!;
    const warmOut = miEmotionState.recordWarmMoment(warmKind, Date.now());
    const bondLabel = miEmotionState.getBondLabel();
    strategy = warmKind === 'compliment' ? 'shy_deflect' : 'warm_reciprocate';
    emo = warmKind === 'compliment' ? 'curious' : 'happy';
    forcedPreset = warmOut.acutePreset;
    forcedHandPose = warmOut.handPose;
    forcedEmote = warmOut.emoteGlyph;
    forcedLingering = warmKind === 'praise_work' ? 'playful' : warmKind === 'compliment' ? 'shy' : 'warm';
    forcedHeartsAllowed = warmOut.heartsAllowed;
    gesture = warmKind === 'praise_work' ? 'hop' : 'tilt';
    if (warmKind === 'praise_work') {
      reply = pickCarouselLine(
        [
          `...heh, really${nameTag}? okay, my chest just puffed up a little.`,
          '...thank you! i actually tried extra hard on that.',
          '...gold star accepted with maximum quiet pride.',
          '...hearing that from you feels brighter than the lantern.',
        ],
        seedHint,
      );
    } else if (warmKind === 'love_affection') {
      reply = pickCarouselLine(
        [
          `...oh. my whole face just turned warm${nameTag}. i’m really glad it’s you.`,
          '...tucking those words right under my collar so they stay warm.',
          '...i feel the exact same way. you make this little disc feel like home.',
          '...h-hey, say that gently or my heart will hop right out of my cloak.',
        ],
        seedHint,
      );
    } else if (warmKind === 'miss_you') {
      reply = pickCarouselLine(
        [
          `...i missed you too${nameTag}. it got way too quiet without your voice.`,
          '...really? i kept glancing toward the horizon hoping you’d come back.',
          '...my shoulders dropped right down the second you spoke.',
          '...glad you’re here again. stay beside the lantern a bit.',
        ],
        seedHint,
      );
    } else if (warmKind === 'comfort') {
      reply = pickCarouselLine(
        [
          '...thank you. knowing you’re right there makes the white edge feel smaller.',
          '...mm... okay. breathing easier already.',
          '...you always know how to make the silence feel soft instead of heavy.',
          '...stay right there a second. that helped more than you know.',
        ],
        seedHint,
      );
    } else {
      reply = pickCarouselLine(
        [
          `...h-hey! don’t just drop compliments out of nowhere${nameTag}.`,
          '...my ears definitely just turned pink. looking at my boots now.',
          '...o-oh... thank you. hiding halfway behind my mittens.',
          '...saying that so casually is totally unfair... thank you though.',
        ],
        seedHint,
      );
    }
    thought = `warmth (${warmKind}) boosted bond (${bondLabel}, ${warmOut.sharedMomentsCount} moments)`;
  }
  // 5q4. User Emotional Support ("i'm sad", "rough day", "i'm tired", "anxious", "lonely")
  else if (
    /\b(i(?:'m|\s+am)\s+(?:so\s+|really\s+|a\s+bit\s+)?(?:sad|lonely|tired|exhausted|anxious|stressed|overwhelmed|down|hurt|crying)|had\s+a\s+(?:rough|bad|hard|long|terrible)\s+day|feel(?:ing)?\s+(?:sad|lonely|down|empty|awful|tired))\b/.test(
      lower,
    )
  ) {
    miEmotionState.recordSharedMoment('chat_warm', Date.now());
    strategy = 'gentle_comfort';
    emo = 'happy';
    forcedPreset = 'touched_teary';
    forcedHandPose = 'hands_wistful_clutch';
    forcedEmote = 'heart';
    forcedLingering = 'warm';
    forcedHeartsAllowed = true;
    gesture = 'tilt';
    reply = pickCarouselLine(
      [
        `...hey${nameTag}. come sit by the lantern with me. you don’t have to fix anything right now.`,
        '...i’m really sorry today felt heavy. i’ll stay quiet right beside you for as long as you need.',
        '...take a slow breath with me. we can just watch the snow drift until it feels lighter.',
        '...you carried a lot today. rest right here on the disc—i’ve got the quiet watched.',
      ],
      seedHint,
    );
    thought = 'gentle emotional comfort & quiet presence';
  }
  // 5q5. Bond & Closeness Check ("do you like me?", "are we friends?", "how close are we?")
  else if (
    /\b(do\s+you\s+(?:like|love|trust)\s+me|are\s+we\s+(?:friends|close)|how\s+close\s+are\s+we|what\s+am\s+i\s+to\s+you)\b/.test(
      lower,
    )
  ) {
    const bond = miEmotionState.getBondLevel();
    const moments = miEmotionState.getSharedMomentsCount();
    strategy = sulky ? 'quiet_presence' : 'warm_reciprocate';
    if (sulky) {
      emo = 'annoyed';
      forcedPreset = 'tsundere_avert';
      forcedHandPose = 'hands_tsundere_turn';
      reply = '...hmph. ask me again after you stop poking me and say sorry. (still a little yes, though.)';
    } else if (bond >= 0.62) {
      emo = 'happy';
      forcedPreset = 'adore_brief';
      forcedHandPose = 'hands_wistful_clutch';
      forcedEmote = 'heart';
      forcedHeartsAllowed = true;
      reply = pickCarouselLine(
        [
          `...of course i do${nameTag}. after ${Math.max(1, moments)} little moments together, you’re my favorite person out here.`,
          '...really close. my whole mood brightens the second you step onto this disc.',
        ],
        seedHint,
      );
    } else {
      emo = 'happy';
      forcedPreset = 'shy_avert';
      forcedHandPose = 'hands_shy_fidget';
      forcedEmote = 'heart';
      forcedHeartsAllowed = true;
      reply = pickCarouselLine(
        [
          `...yeah, i really like having you here${nameTag}. every little visit makes this place warmer.`,
          '...definitely friends. glad you keep coming back to hang out with me.',
        ],
        seedHint,
      );
    }
    thought = `bond query (bond=${bond.toFixed(2)}, moments=${moments})`;
  }
  // 5q6. Secrets & Quiet Inner Thoughts ("tell me a secret", "what are you thinking?")
  else if (/\b(tell\s+me\s+a\s+secret|got\s+any\s+secrets?|what\s+are\s+you\s+thinking|penny\s+for\s+your\s+thoughts)\b/.test(lower)) {
    strategy = 'curious_followup';
    emo = 'smug';
    forcedPreset = /\bsecret\b/.test(lower) ? 'smug_cat' : 'daydreaming';
    forcedHandPose = /\bsecret\b/.test(lower) ? 'hands_scheming_rub' : 'hands_chin_think';
    forcedLingering = /\bsecret\b/.test(lower) ? 'playful' : 'curious';
    reply = /\bsecret\b/.test(lower)
      ? pickCarouselLine(
          [
            '...don’t tell anyone, but sometimes i nudge the middle cup when you blink.',
            '...secret? i practice my proud face in the standing mirror when nobody is looking.',
            '...okay, one secret: my favorite sound on this whole disc is the last slow note of the carousel.',
            '...sometimes i count your footsteps in the snow after you walk away.',
          ],
          seedHint,
        )
      : pickCarouselLine(
          [
            '...wondering where the snow goes once it drifts past the ink rim.',
            '...thinking about whether the reflection in the mirror has its own little carousel too.',
            '...just thinking how much warmer this white floor feels when you’re talking to me.',
            '...trying to decide what to sketch next on the easel.',
          ],
          seedHint,
        );
    thought = 'sharing quiet Project Carousel secret / inner thought';
  }
  // ---- Route 6: Grudge Continuity Override (when grumpy & not apologizing/comforting) ----
  else if (
    liveGrudge >= 0.38 &&
    !/\b(sad|lonely|tired|rough\s+day|bad\s+day|anxious|hurt|exhausted|cry|alone)\b/.test(lower)
  ) {
    strategy = /^(?:hi|hey|hello|yo|hiya|morning)\b/.test(lower) ? 'greeting_soft' : 'playful_tease';
    applyBundle(pickSynced('chat_mood', 'annoyed'));
    thought = `grudge-synced reply (grudge=${liveGrudge.toFixed(2)}, pokes=${livePokeCount})`;
  }
  // ---- Route 7: Rich Social, Conversational & Multi-Turn Reasoning ----
  else if (/\b(who\s+are\s+you|what\s+are\s+you|are\s+you\s+real|are\s+you\s+ai|your\s+name)\b/.test(lower)) {
    strategy = 'curious_followup';
    emo = 'curious';
    forcedPreset = 'curious_headtilt';
    reply = pickCarouselLine(
      [
        "...i'm mi. i live on this floating disc.",
        "mi. mostly quiet. don't poke my cheeks.",
        "...i'm mi. still deciding if the mirror is trustworthy.",
        "...just mi. i draw, wind the carousel, and remember who talks to me.",
      ],
      seedHint,
    );
    thought = 'identity response';
  } else if (/^(?:hi|hey|hello|yo|hiya|sup|morning|good\s+morning|good\s+afternoon|good\s+evening|im\s+back|i'm\s+back)\b/.test(lower)) {
    strategy = 'greeting_soft';
    emo = 'happy';
    gesture = 'wave';
    forcedPreset = 'gentle_smile';
    carouselYumiNet.drives.loneliness = Math.max(0.08, carouselYumiNet.drives.loneliness - 0.24);
    carouselYumiNet.drives.curiosity = Math.min(0.95, carouselYumiNet.drives.curiosity + 0.08);
    reply = pickCarouselLine(
      [
        `...oh, hi${nameTag}. i was just watching ${focusPhrase}.`,
        `hey${nameTag}. it's quieter when you're not here.`,
        `...you're back${nameTag}. saved you a spot by the gazebo.`,
        `oh! hi${nameTag}. the disc feels warmer already.`,
      ],
      seedHint,
    );
    thought = `grounded carousel greeting near ${focusPhrase}`;
  } else if (/\b(bye|goodbye|goodnight|good\s+night|see\s+you|leaving|gotta\s+go|sleep|gn)\b/.test(lower)) {
    strategy = 'farewell_soft';
    emo = 'sad';
    gesture = 'wave';
    forcedPreset = 'lonely_wistful';
    reply = pickCarouselLine(
      [
        `...okay. i'll keep the lantern warm for you${nameTag}.`,
        `bye${nameTag}. don't take too long, okay?`,
        "...goodnight. i'll watch the snow until you come back.",
        `...rest well${nameTag}. i'll be right here on the disc.`,
      ],
      seedHint,
    );
    thought = 'gentle carousel farewell';
  } else if (/\b(sad|lonely|tired|rough\s+day|bad\s+day|anxious|hurt|exhausted|cry|alone|stressed|overwhelmed|depressed)\b/.test(lower)) {
    strategy = 'gentle_comfort';
    applyBundle(pickSynced('chat_mood', 'sad'));
    thought = 'quiet comfort by tender expert';
  } else if (/\b(thank\s+you|thanks|ty|tysm|appreciate\s+you)\b/.test(lower)) {
    strategy = 'warm_reciprocate';
    applyBundle(pickSynced('chat_mood', 'happy'));
    reply = pickCarouselLine(
      [
        `...of course${nameTag}. anytime.`,
        '...mm. glad i could help a little.',
        '...no need to thank me. stay warm.',
      ],
      seedHint,
    );
    thought = 'warm gratitude reciprocation';
  } else if (/\b(cute|pretty|adorable|love\s+you|smart|sweet|good\s+girl|best|awesome|clever|funny)\b/.test(lower)) {
    strategy = 'warm_reciprocate';
    const shyNow = dominantExpert === 'tender' || (cortexTurn.output.moeWeights.shy ?? 0.25) > 0.24;
    applyBundle(pickSynced('chat_mood', shyNow ? 'surprised' : 'happy'));
    forcedPreset = shyNow ? 'flustered_blush' : 'gentle_smile';
    forcedHandPose = shyNow ? 'hands_shy_fidget' : 'hands_happy_clap';
    forcedEmote = 'heart';
    thought = 'warm/shy compliment reciprocation';
  } else if (/\b(poke|boop|bonk|tease|short|tiny|silly|weird|smol)\b/.test(lower)) {
    strategy = 'playful_tease';
    applyBundle(pickSynced('chat_mood', dominantExpert === 'mischievous' ? 'smug' : 'annoyed'));
    thought = 'witty deadpan response to teasing';
  } else if (/\b(play|game|bored|what\s+should\s+we\s+do|something\s+fun)\b/.test(lower)) {
    strategy = 'play_invite';
    const gameChoice = Math.abs(seedHint) % 3;
    if (gameChoice === 0) {
      applyBundle(pickSynced('shell_cups', 'smug'));
      carouselAction = { walkTo: 'shell_cups', lookAt: 'shell_cups', shuffleCups: true };
    } else if (gameChoice === 1) {
      applyBundle(pickSynced('tictactoe', 'curious'));
      carouselAction = { walkTo: 'tictactoe', lookAt: 'tictactoe' };
    } else {
      applyBundle(pickSynced('ball', 'happy'));
      carouselAction = { walkTo: 'ball', lookAt: 'ball', kickBall: true };
    }
    thought = 'proactive game invite on the disc';
  } else if (/\b(tell\s+me\s+a\s+(?:joke|story|secret|fact)|say\s+something\s+(?:funny|weird|deep|nice))\b/.test(lower)) {
    strategy = 'playful_tease';
    applyBundle(pickSynced('chat_mood', dominantExpert === 'existential' ? 'curious' : 'smug'));
    reply = pickCarouselLine(
      [
        '...secret: sometimes i move the middle cup twice just to see if you notice.',
        '...once i watched the mirror for ten minutes waiting for it to sneeze. it didn’t.',
        '...fact: crayon flowers never wilt, even when snow sits on them all week.',
        '...joke: the wooden blocks claim they are balanced. they are lying.',
        '...story: a grey ball rolled across the whole disc, bumped a rock, and pretended it meant to.',
      ],
      seedHint,
    );
    thought = 'shared original Project Carousel story/joke/secret';
  } else if (/\b(remember|recall|forgot|forget|earlier|before|last\s+time)\b/.test(lower)) {
    strategy = 'recall_memory';
    const externalMem = ctx.recalledMemories?.find(
      (m) =>
        m.score >= 0.42 &&
        (butterfliesPresent || !/butterfl/i.test(m.text)) &&
        !/\b(ko-?fi|planted\s+by|meadow|puddle|atelier|pinwheel)\b/i.test(m.text),
    );
    if (topHopfield) {
      const topic = topHopfield.meta.topic.replace(/^user name:\s*/i, '');
      emo = 'curious';
      forcedPreset = 'soft_content';
      reply = pickCarouselLine(
        [
          `...mm. i still remember ${topic}.`,
          `...yeah, we talked about ${topic} earlier.`,
          `...kept ${topic} tucked safely in my head.`,
        ],
        seedHint,
      );
      thought = `Hopfield memory recall (${Math.round(topHopfield.cosineSimilarity * 100)}%)`;
    } else if (externalMem) {
      emo = 'happy';
      forcedPreset = 'gentle_smile';
      reply = `...mm. i remember ${externalMem.text.slice(0, 48).toLowerCase()}.`;
      thought = `episodic recall (${Math.round(externalMem.score * 100)}%)`;
    } else if (knownName) {
      emo = 'happy';
      forcedPreset = 'gentle_smile';
      reply = `...i remember you, ${knownName.toLowerCase()}, and our quiet disc.`;
      thought = 'recalled creator name & disc anchor';
    } else {
      applyBundle(pickSynced('chat_mood', 'curious'));
      reply = '...little pieces drift back. remind me which moment you mean?';
      thought = 'invited memory cue';
    }
  } else {
    // Smart Contextual Choice / Topic / Hopfield / Expert Synthesis!
    const choicePair = extractChoiceOptions(lower);
    const topicNoun = extractConversationTopic(text);
    const externalMem = ctx.recalledMemories?.find(
      (m) =>
        m.score >= 0.5 &&
        (butterfliesPresent || !/butterfl/i.test(m.text)) &&
        !/\b(ko-?fi|planted\s+by|meadow|puddle|atelier|pinwheel)\b/i.test(m.text),
    );

    if (choicePair) {
      const [optA, optB] = choicePair;
      const pickFirst =
        /\b(snow|winter|night|twilight|quiet|warm|tea|draw|music|carousel|lantern|cat|moon|stars)\b/.test(optA) ||
        seedHint % 2 === 0;
      const chosen = pickFirst ? optA : optB;
      const other = pickFirst ? optB : optA;
      strategy = 'curious_followup';
      applyBundle(pickSynced('chat_mood', dominantExpert === 'mischievous' ? 'smug' : 'curious'));
      reply = pickCarouselLine(
        [
          `...hmm. ${chosen}, definitely. ${other} is alright too, though.`,
          `...probably ${chosen}. fits this quiet disc better.`,
          `...i'd pick ${chosen}${nameTag}. what about you?`,
        ],
        seedHint,
      );
      thought = `reasoned choice between "${optA}" and "${optB}"`;
    } else if (topicNoun && /\?|^(?:do you|what do you|how|why|tell me|favorite|prefer)/i.test(lower)) {
      strategy = 'curious_followup';
      const moodForTopic: CarouselDialogueMood =
        dominantExpert === 'mischievous'
          ? 'smug'
          : dominantExpert === 'tender'
            ? 'happy'
            : 'curious';
      applyBundle(pickSynced('chat_mood', moodForTopic));
      reply = pickCarouselLine(
        [
          `...hmm. ${topicNoun} sounds interesting. tell me what you like about it?`,
          `...i think ${topicNoun} would fit right in beside the lantern.`,
          `...honestly? ${topicNoun} makes me curious. could i draw it on the easel?`,
          `...never seen ${topicNoun} up close on this disc, but i like hearing you talk about it.`,
        ],
        seedHint,
      );
      thought = `contextual topic reasoning about "${topicNoun}"`;
    } else if (topHopfield && topHopfield.cosineSimilarity >= 0.56 && topHopfield.meta.topic.length >= 3) {
      strategy = 'recall_memory';
      applyBundle(pickSynced('chat_mood', 'curious'));
      const cleanTopic = topHopfield.meta.topic.replace(/^user name:\s*/i, '');
      reply = pickCarouselLine(
        [
          `...that reminds me of ${cleanTopic}.`,
          `...mm, connects back to ${cleanTopic} from earlier.`,
        ],
        seedHint,
      );
      thought = `hopfield recall (${Math.round(topHopfield.cosineSimilarity * 100)}%)`;
    } else if (externalMem && externalMem.score >= 0.58) {
      strategy = 'recall_memory';
      applyBundle(pickSynced('chat_mood', 'happy'));
      reply = `...reminds me of when you mentioned ${externalMem.text.slice(0, 42).toLowerCase()}.`;
      thought = `episodic memory resonance (${Math.round(externalMem.score * 100)}%)`;
    } else {
      // Let our 1.47M Built-In Cortex's specialized strategies & 12-gate MoE shine first!
      const cortexStrat = cortexTurn.output.topStrategy;
      if (cortexStrat === 'starry_wonder') {
        strategy = 'starry_wonder';
        emo = 'surprised';
        forcedRig = 'starry_eyed';
        forcedPreset = 'fascinated_sparkle';
        forcedHandPose = 'hands_happy_clap';
        forcedEmote = 'sparkle';
        forcedLingering = 'warm';
        gesture = 'hop';
        reply = pickCarouselLine(
          [
            `...oh! look how bright that is${nameTag}. i barely even want to blink.`,
            '...little sparkles right behind my eyes. makes the whole disc feel like magic.',
            '...whoa. didn’t think plain white paper could shimmer like that.',
          ],
          seedHint,
        );
        thought = '1.47M Built-In Cortex triggered starry_wonder (awe gate)';
      } else if (cortexStrat === 'skeptical_probe') {
        strategy = 'skeptical_probe';
        emo = 'curious';
        forcedRig = 'skeptical';
        forcedPreset = 'skeptical_squint';
        forcedHandPose = 'hands_hips_pout';
        forcedEmote = 'question';
        forcedLingering = 'curious';
        reply = pickCarouselLine(
          [
            `...hmm. narrowing my eyes at you${nameTag}. are you totally sure about that?`,
            '...wait a second. that sounds mildly suspicious.',
            '...really? tilting my head and checking if you’re bluffing.',
          ],
          seedHint,
        );
        thought = '1.47M Built-In Cortex triggered skeptical_probe (curious+stubborn gates)';
      } else if (cortexStrat === 'serene_muse') {
        strategy = 'serene_muse';
        emo = 'happy';
        forcedRig = 'serene';
        forcedPreset = 'zen_peaceful';
        forcedHandPose = 'hands_rest';
        forcedLingering = 'warm';
        reply = pickCarouselLine(
          [
            `...everything feels steady and quiet right here${nameTag}. nice just breathing.`,
            '...soft air, calm floor, zero hurry at all.',
            '...it’s peaceful when the whole disc settles down like this.',
          ],
          seedHint,
        );
        thought = '1.47M Built-In Cortex triggered serene_muse (serene gate)';
      } else if (cortexStrat === 'nostalgic_reflect') {
        strategy = 'nostalgic_reflect';
        emo = 'sad';
        forcedRig = 'nostalgic';
        forcedPreset = 'daydreaming';
        forcedHandPose = 'hands_wistful_clutch';
        forcedLingering = 'wistful';
        reply = pickCarouselLine(
          [
            `...funny how quiet moments stay tucked between the pages${nameTag}.`,
            '...i still remember how still this disc felt the first time you spoke to me.',
            '...some hours linger warm long after the light shifts.',
          ],
          seedHint,
        );
        thought = '1.47M Built-In Cortex triggered nostalgic_reflect';
      } else if (cortexStrat === 'proud_boast') {
        strategy = 'proud_boast';
        emo = 'smug';
        forcedRig = 'proud';
        forcedPreset = 'proud_puff';
        forcedHandPose = 'hands_hips_pout';
        forcedEmote = 'sparkle';
        forcedLingering = 'warm';
        gesture = 'hop';
        reply = pickCarouselLine(
          [
            `...heh. chin up, ribbon straight—i really nailed that one${nameTag}.`,
            '...not to brag, but even the mirror looked impressed.',
            '...tiny victory puff. i earned that one.',
          ],
          seedHint,
        );
        thought = '1.47M Built-In Cortex triggered proud_boast (proud gate)';
      } else if (cortexStrat === 'tsundere_deflect') {
        strategy = 'tsundere_deflect';
        emo = 'annoyed';
        forcedRig = 'tsundere';
        forcedPreset = 'tsundere_avert';
        forcedHandPose = 'hands_tsundere_turn';
        forcedLingering = 'shy';
        reply = pickCarouselLine(
          [
            '...h-hmph. i’m only standing here because the light is good.',
            '...don’t get smug. i wasn’t waiting for you or anything.',
            '...fine, maybe i listened a tiny bit. don’t make a deal of it.',
          ],
          seedHint,
        );
        thought = '1.47M Built-In Cortex triggered tsundere_deflect (stubborn+shy gates)';
      } else if (cortexStrat === 'tender_reassure') {
        strategy = 'tender_reassure';
        emo = 'happy';
        forcedRig = 'affectionate';
        forcedPreset = 'adore_brief';
        forcedHandPose = 'hands_rest';
        forcedEmote = 'heart';
        forcedLingering = 'warm';
        reply = pickCarouselLine(
          [
            `...you can tell me anything${nameTag}. i’ll keep it quiet and safe.`,
            '...glad you trusted me with that. staying right beside you.',
            '...mm. my whole disc feels softer when you lean in like that.',
          ],
          seedHint,
        );
        thought = '1.47M Built-In Cortex triggered tender_reassure (tender gate)';
      } else {
        // Modulate rich open-ended reply across 120+ mood-synced lines by live MoE expert & drives
        const openMood: CarouselDialogueMood =
          (ctx.drives?.energy ?? 0.7) < 0.35 || cs.era === 'twilight'
            ? 'sleepy'
            : dominantExpert === 'mischievous'
              ? 'smug'
              : dominantExpert === 'tender'
                ? 'happy'
                : dominantExpert === 'existential'
                  ? 'curious'
                  : text.includes('?')
                    ? 'curious'
                    : 'neutral';
        strategy =
          openMood === 'smug'
            ? 'playful_tease'
            : openMood === 'happy'
              ? 'warm_reciprocate'
              : openMood === 'curious'
                ? 'curious_followup'
                : 'quiet_presence';
        applyBundle(pickSynced('chat_mood', openMood));
        thought = `open carousel reply via ${CAROUSEL_EXPERT_LABELS[dominantExpert]} (${openMood})`;
      }
    }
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
  const finalLingering = forcedLingering ?? mapped.lingering;

  if (strategy !== 'apology_forgive') {
    miEmotionState.recordDialogueTurn({
      acutePreset: finalPreset,
      category: finalLingering,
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
    secondaryTint: forcedSecondaryTint,
    handPose: finalHandPose,
    emoteCue: finalEmote,
    heartsAllowed:
      sulky && strategy !== 'apology_forgive'
        ? false
        : forcedHeartsAllowed !== null
          ? forcedHeartsAllowed
          : exprCue.heartsAllowed,
    lingeringCategory: finalLingering,
    gesture,
    strategy,
    thought,
    actionSummary: `Carousel Mi Net · ${CAROUSEL_EXPERT_LABELS[dominantExpert]}`,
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
