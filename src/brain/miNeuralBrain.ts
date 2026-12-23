/**
 * Mi's Continuous Neural Mixture-of-Experts (MoE) Rig & Emotion Engine
 * ---------------------------------------------------------------------
 * Pure TypeScript Float32Array neural engine (zero ML libraries, < 1.2ms per tick).
 *
 * Architecture (~41,852 trainable Float32Array parameters):
 *  - Sensory + 4D Affect + 6-ch OU Smooth Noise Input: 84 floats
 *  - Gating Network:     Dense(84 -> 32) + SiLU -> Dense(32 -> 6) + DirectSkip(84 -> 6)
 *                        Softmax(logits / gateTemperature) with temporal smoothing & load balance
 *  - 6 Specialist Experts (E0..E5), each with its own trainable W1(32x84), b1(32), W2(24x32), b2(24):
 *      E0: Bouncy / Playful
 *      E1: Shy / Bashful
 *      E2: Lonely / Wistful
 *      E3: Mischievous / Smug
 *      E4: Dreamy / Drowsy
 *      E5: Quirky / Unpredictable Wildcard
 *  - Recurrent Memory:   GRU(24 -> 32) on MoE-blended latent
 *  - Shared Trunk:       Dense(56 -> 64) + tanh
 *  - Continuous Rig Head:        Dense(64 -> 17) + DirectSkip(84 -> 17)
 *  - Procedural Expression Head: Dense(64 -> 7)  + DirectSkip(84 -> 7)
 *  - Action Policy Head:         Dense(64 -> 23) + DirectSkip(84 -> 23)
 *  - 18-Emotion Affinity Head:   Dense(64 -> 18)
 *  - Value Critic Head V(s):     Dense(64 -> 1)
 */

import type { NeuralExpressionChannels, NeuralRigChannels } from '../types';
import {
  createDefaultAffective4D,
  createDefaultDrives,
  EMOTION_COUNT,
  MI_EMOTIONS,
  type AffectiveCore4D,
  type InternalDrives,
  type MiEmotionId,
} from './miEmotions';

export type { AffectiveCore4D, InternalDrives, MiEmotionId };
export { createDefaultAffective4D, createDefaultDrives, EMOTION_COUNT, MI_EMOTIONS };

export const SENSORY_DIM = 84;
export const OU_CHANNELS = 6;
export const OU_OFFSET = 78; // sensory[78..83] holds live 6-ch Ornstein-Uhlenbeck smooth drift

export const EXPERT_COUNT = 12;
export const GATE_H_DIM = 48;
export const EXPERT_H_DIM = 32;
export const EXPERT_OUT_DIM = 24;
export const GRU_DIM = 32;
export const GRU_IN_DIM = EXPERT_OUT_DIM + GRU_DIM; // 56
export const TRUNK_IN_DIM = EXPERT_OUT_DIM + GRU_DIM; // 56
export const TRUNK_DIM = 64;

export const RIG_DIM = 17;
export const EXPR_DIM = 7;

export const EXPERT_META: ReadonlyArray<{
  id: string;
  index: number;
  name: string;
  shortName: string;
  color: string;
  description: string;
}> = [
  {
    id: 'playful',
    index: 0,
    name: 'E0 · Bouncy / Playful',
    shortName: 'Playful',
    color: '#2e7d55',
    description: 'lively head bobs, wide hand arcs, springy walk bounce, bright eyes',
  },
  {
    id: 'shy',
    index: 1,
    name: 'E1 · Shy / Bashful',
    shortName: 'Shy',
    color: '#b34b68',
    description: 'tucked chin, sideways shoulder, eye-dart peeks, tucked hands, blush',
  },
  {
    id: 'lonely',
    index: 2,
    name: 'E2 · Lonely / Wistful',
    shortName: 'Lonely',
    color: '#4e3c5c',
    description: 'soft forward slump, lingering horizon gaze, droopy lids, drifting steps',
  },
  {
    id: 'mischievous',
    index: 3,
    name: 'E3 · Mischievous / Smug',
    shortName: 'Mischievous',
    color: '#6b3e73',
    description: 'cocked head, lopsided smirk, asymmetric floating hands, jaunty stride',
  },
  {
    id: 'dreamy',
    index: 4,
    name: 'E4 · Dreamy / Drowsy',
    shortName: 'Dreamy',
    color: '#4b5b78',
    description: 'heavy eyelids, slow long blinks, floating head sway, lazy shuffle',
  },
  {
    id: 'quirky',
    index: 5,
    name: 'E5 · Quirky / Wildcard',
    shortName: 'Quirky',
    color: '#8f5d2b',
    description: 'unexpected micro-tilts, sudden sky glances, eccentric hand orbits',
  },
  {
    id: 'tender',
    index: 6,
    name: 'E6 · Tender / Affectionate',
    shortName: 'Tender',
    color: '#c0546e',
    description: 'warm forward lean, gentle lifted hands, rosy cheeks, fond steady gaze',
  },
  {
    id: 'proud',
    index: 7,
    name: 'E7 · Proud / Confident',
    shortName: 'Proud',
    color: '#b8761c',
    description: 'chin tilted up, upright tall posture, buoyant stride, confident puff',
  },
  {
    id: 'curious',
    index: 8,
    name: 'E8 · Curious / Observant',
    shortName: 'Curious',
    color: '#257a8a',
    description: 'inquisitive head tilt, scanning eyes, alert poised hands, eager step',
  },
  {
    id: 'stubborn',
    index: 9,
    name: 'E9 · Stubborn / Guarded',
    shortName: 'Stubborn',
    color: '#9e3535',
    description: 'angled-away shoulder, firm brow glare, puffed cheeks, guarded stance',
  },
  {
    id: 'awe',
    index: 10,
    name: 'E10 · Awe / Starstruck',
    shortName: 'Awe',
    color: '#7c46a6',
    description: 'wide sparkling gaze, breathless lifted hands, slow mesmerized wonder',
  },
  {
    id: 'serene',
    index: 11,
    name: 'E11 · Serene / Grounded',
    shortName: 'Serene',
    color: '#2f7d65',
    description: 'centered calm balance, unhurried breath, soft composed stillness',
  },
];

export const RIG_CHANNEL_NAMES = [
  'headYawOffset',
  'headPitchOffset',
  'headTiltRollZ',
  'eyeDartX',
  'eyeDartY',
  'gazeAvoidance',
  'torsoLeanForward',
  'torsoSlump',
  'shoulderAngleAway',
  'walkBounceAmp',
  'walkStrideCadence',
  'walkHesitation',
  'handHeightOffset',
  'handSpread',
  'handAsymmetry',
  'cloakSwayAmp',
  'breathSpeed',
] as const;

export const EXPR_CHANNEL_NAMES = [
  'eyelidDroop',
  'eyeSquintHappy',
  'browTilt',
  'mouthCurve',
  'mouthOpen',
  'blushIntensity',
  'blinkRateScale',
] as const;

export const EMBODIED_ACTIONS = [
  'interact_lamp',
  'interact_tree',
  'interact_puddle',
  'interact_sprout',
  'interact_books',
  'interact_sun',
  'interact_mailbox',
  'sit_bench',
  'walk_easel',
  'walk_floor',
  'peer_horizon_edge',
  'approach_camera',
  'step_back_shy',
  'follow_floor_tap',
  'watch_user_drawing',
  'spawn_favorite_toy',
  'kick_ball',
  'toggle_beret',
  'shift_atmosphere',
  'leave_quiet_note',
  'emote_affection',
  'emote_pout',
  'idle_rest_nap',
  'draw_spontaneous_doodle',
] as const;

export type EmbodiedActionId = (typeof EMBODIED_ACTIONS)[number];
export const ACTION_COUNT = EMBODIED_ACTIONS.length; // 24

export const ACTION_LABELS: Record<EmbodiedActionId, string> = {
  interact_lamp: 'toggle streetlamp',
  interact_tree: 'ring wind chimes',
  interact_puddle: 'splash paper boat',
  interact_sprout: 'water tiny sprout',
  interact_books: 'flip storybooks',
  interact_sun: 'wave at sky',
  interact_mailbox: 'check mailbox',
  sit_bench: 'rest on bench',
  walk_easel: 'inspect easel',
  walk_floor: 'walk to sketchbook',
  peer_horizon_edge: 'peer over paper edge',
  approach_camera: 'step closer to you',
  step_back_shy: 'step back shyly',
  follow_floor_tap: 'trot to tapped spot',
  watch_user_drawing: 'watch you draw',
  spawn_favorite_toy: 'bring out a toy',
  kick_ball: 'nudge the ball',
  toggle_beret: 'adjust hat',
  shift_atmosphere: 'shift sky mood',
  leave_quiet_note: 'slip note in mailbox',
  emote_affection: 'warm happy emote',
  emote_pout: 'soft pout',
  idle_rest_nap: 'doze & nap',
  draw_spontaneous_doodle: 'sketch a spontaneous doodle',
};

export interface ReflexOutput {
  gazeFinger: number;
  gazeCamera: number;
  gazeShyAway: number;
  gazeInterest: number;
  headTilt: number;
  bodyLean: number;
  speedScale: number;
}

export interface NeuralForwardResult {
  expertWeights: Float32Array; // 12 smooth gate probabilities
  rig: NeuralRigChannels;
  expr: NeuralExpressionChannels;
  reflex: ReflexOutput;
  actionProbs: Float32Array; // 24
  emotionLogits: Float32Array; // 30
  value: number;
}

export interface MoEControlConfig {
  gateMode: 'auto' | 'manual';
  manualExpertWeights: number[];
  soloExpert: number | null; // 0..11 or null
  mutedExperts: boolean[];
  ouAmplitude: number; // 0 .. 1.8 (default 0.85)
  ouDriftSpeed: number; // 0.2 .. 2.5 (default 0.9)
  gateTemperature: number; // 0.25 .. 2.5 (default 0.9)
  gateSmoothing: number; // 0.05 .. 0.96 (default 0.78)
  bodyExpressionScale: number; // 0 .. 2.0 (default 1.0)
  facialExpressionScale: number; // 0 .. 2.0 (default 1.0)
}

export function createDefaultMoEConfig(): MoEControlConfig {
  return {
    gateMode: 'auto',
    manualExpertWeights: Array.from({ length: EXPERT_COUNT }, (_, i) =>
      i === 0 ? 0.14 : Number((0.86 / (EXPERT_COUNT - 1)).toFixed(3)),
    ),
    soloExpert: null,
    mutedExperts: Array.from({ length: EXPERT_COUNT }, () => false),
    ouAmplitude: 0.85,
    ouDriftSpeed: 0.9,
    gateTemperature: 0.9,
    gateSmoothing: 0.78,
    bodyExpressionScale: 1.0,
    facialExpressionScale: 1.0,
  };
}

export interface NeuralLayerDescriptor {
  id: string;
  label: string;
  group: 'Gate' | 'Experts' | 'Memory' | 'Heads' | 'Direct Synapses';
  rows: number;
  cols: number;
  offset: number;
  biasOffset: number | null;
  biasLen: number;
}

export interface LayerStats {
  min: number;
  max: number;
  mean: number;
  std: number;
  activePct: number;
  count: number;
  frozen: boolean;
}

export interface NamedSynapseSource {
  index: number;
  label: string;
  category: 'Drives' | 'Affect 4D' | 'Touch & Camera' | 'Environment' | 'OU Noise';
}

export const NAMED_SYNAPSE_SOURCES: ReadonlyArray<NamedSynapseSource> = [
  // Drives
  { index: 66, label: 'Shyness', category: 'Drives' },
  { index: 64, label: 'Loneliness', category: 'Drives' },
  { index: 65, label: 'Trust', category: 'Drives' },
  { index: 67, label: 'Playfulness', category: 'Drives' },
  { index: 62, label: 'Energy', category: 'Drives' },
  { index: 63, label: 'Curiosity', category: 'Drives' },
  { index: 68, label: 'Patience', category: 'Drives' },
  { index: 69, label: 'Attachment', category: 'Drives' },
  { index: 70, label: 'Overstimulation', category: 'Drives' },
  // 4D Affect
  { index: 71, label: 'Valence (Mood)', category: 'Affect 4D' },
  { index: 72, label: 'Arousal (Energy)', category: 'Affect 4D' },
  { index: 73, label: 'Social Openness', category: 'Affect 4D' },
  { index: 74, label: 'Mischief', category: 'Affect 4D' },
  // Touch & Camera
  { index: 30, label: 'User Zoom Close', category: 'Touch & Camera' },
  { index: 32, label: 'Camera Stare Duration', category: 'Touch & Camera' },
  { index: 37, label: 'Head Pat', category: 'Touch & Camera' },
  { index: 40, label: 'Cheek Rub', category: 'Touch & Camera' },
  { index: 41, label: 'Body Hold', category: 'Touch & Camera' },
  { index: 43, label: 'Rapid Poke', category: 'Touch & Camera' },
  { index: 44, label: 'Floor Tap', category: 'Touch & Camera' },
  { index: 58, label: 'User Drawing Now', category: 'Touch & Camera' },
  // Environment
  { index: 48, label: 'Ambient Light (Day/Dusk)', category: 'Environment' },
  { index: 51, label: 'Rain / Drizzle', category: 'Environment' },
  { index: 52, label: 'Streetlamp Lit', category: 'Environment' },
  // OU Smooth Noise
  { index: 78, label: 'OU Noise 1', category: 'OU Noise' },
  { index: 79, label: 'OU Noise 2', category: 'OU Noise' },
  { index: 80, label: 'OU Noise 3', category: 'OU Noise' },
  { index: 81, label: 'OU Noise 4', category: 'OU Noise' },
  { index: 82, label: 'OU Noise 5', category: 'OU Noise' },
  { index: 83, label: 'OU Noise 6', category: 'OU Noise' },
];

export interface NamedSynapseTarget {
  key: string;
  label: string;
  category: 'Experts (Gate)' | 'Rig Channels' | 'Expressions' | 'Discrete Actions';
  layerId: 'direct_gate' | 'direct_rig' | 'direct_expr' | 'direct_policy';
  row: number;
}

export const NAMED_SYNAPSE_TARGETS: ReadonlyArray<NamedSynapseTarget> = [
  ...EXPERT_META.map((e) => ({
    key: `expert:${e.index}`,
    label: e.name,
    category: 'Experts (Gate)' as const,
    layerId: 'direct_gate' as const,
    row: e.index,
  })),
  ...RIG_CHANNEL_NAMES.map((name, idx) => ({
    key: `rig:${name}`,
    label: name,
    category: 'Rig Channels' as const,
    layerId: 'direct_rig' as const,
    row: idx,
  })),
  ...EXPR_CHANNEL_NAMES.map((name, idx) => ({
    key: `expr:${name}`,
    label: name,
    category: 'Expressions' as const,
    layerId: 'direct_expr' as const,
    row: idx,
  })),
  ...EMBODIED_ACTIONS.map((act, idx) => ({
    key: `action:${act}`,
    label: `${act} (${ACTION_LABELS[act]})`,
    category: 'Discrete Actions' as const,
    layerId: 'direct_policy' as const,
    row: idx,
  })),
];

export interface EligibilityEntry {
  actionIndex: number;
  trunkSnapshot: Float32Array;
  inputSnapshot: Float32Array;
  probsSnapshot: Float32Array;
  valueEstimate: number;
  traceWeight: number;
  timestamp: number;
}

export interface SerializedMiMind {
  version: 4;
  paramCount: number;
  bootstrapped: boolean;
  totalLearningUpdates: number;
  totalStepsLived: number;
  lastSeenTimestamp: number;
  drives: InternalDrives;
  affective4D: AffectiveCore4D;
  actionPreferences: Record<EmbodiedActionId, number>;
  moeConfig: MoEControlConfig;
  frozenLayers: string[];
  weightsB64: string;
  anchorWeightsB64: string;
  gruHidden: number[];
}

// ============================================================================
// Contiguous Float32Array Parameter Layout + Layer Registry
// ============================================================================
let _cursor = 0;
function allocMatrix(rows: number, cols: number): { offset: number; len: number } {
  const offset = _cursor;
  const len = rows * cols;
  _cursor += len;
  return { offset, len };
}
function allocBias(len: number): { offset: number; len: number } {
  const offset = _cursor;
  _cursor += len;
  return { offset, len };
}

const LAYERS_LIST: NeuralLayerDescriptor[] = [];

function registerLayer(
  id: string,
  label: string,
  group: NeuralLayerDescriptor['group'],
  rows: number,
  cols: number,
  hasBias = true,
): { wOff: number; bOff: number } {
  const w = allocMatrix(rows, cols);
  const b = hasBias ? allocBias(rows) : { offset: -1, len: 0 };
  LAYERS_LIST.push({
    id,
    label,
    group,
    rows,
    cols,
    offset: w.offset,
    biasOffset: hasBias ? b.offset : null,
    biasLen: b.len,
  });
  return { wOff: w.offset, bOff: b.offset };
}

// 1. Gating Network
const L_GATE_W1 = registerLayer('gate_w1', `Gate W1 (${SENSORY_DIM} → ${GATE_H_DIM})`, 'Gate', GATE_H_DIM, SENSORY_DIM, true);
const L_GATE_W2 = registerLayer('gate_w2', `Gate W2 (${GATE_H_DIM} → ${EXPERT_COUNT} Experts)`, 'Gate', EXPERT_COUNT, GATE_H_DIM, true);
const L_DIRECT_GATE = registerLayer('direct_gate', `Direct Synapses → Gate (${EXPERT_COUNT} × ${SENSORY_DIM})`, 'Direct Synapses', EXPERT_COUNT, SENSORY_DIM, false);

// 2. 12 Specialist Neural Experts
const L_EXPERT_W1: Array<{ wOff: number; bOff: number }> = [];
const L_EXPERT_W2: Array<{ wOff: number; bOff: number }> = [];
for (let e = 0; e < EXPERT_COUNT; e++) {
  const short = EXPERT_META[e].shortName;
  L_EXPERT_W1.push(
    registerLayer(`expert_${e}_w1`, `Expert ${e} (${short}) W1 (84 → 32)`, 'Experts', EXPERT_H_DIM, SENSORY_DIM, true),
  );
  L_EXPERT_W2.push(
    registerLayer(`expert_${e}_w2`, `Expert ${e} (${short}) W2 (32 → 24)`, 'Experts', EXPERT_OUT_DIM, EXPERT_H_DIM, true),
  );
}

// 3. Recurrent GRU Memory + Trunk
const L_GRU_Z = registerLayer('gru_z', 'GRU Update Gate Z (56 → 32)', 'Memory', GRU_DIM, GRU_IN_DIM, true);
const L_GRU_R = registerLayer('gru_r', 'GRU Reset Gate R (56 → 32)', 'Memory', GRU_DIM, GRU_IN_DIM, true);
const L_GRU_H = registerLayer('gru_h', 'GRU Candidate H (56 → 32)', 'Memory', GRU_DIM, GRU_IN_DIM, true);
const L_TRUNK = registerLayer('trunk_w', 'Shared MoE Trunk (56 → 64)', 'Memory', TRUNK_DIM, TRUNK_IN_DIM, true);

// 4. Multi-Head Outputs
const L_RIG_HEAD = registerLayer('rig_head', 'Continuous Rig Head (64 → 17)', 'Heads', RIG_DIM, TRUNK_DIM, true);
const L_EXPR_HEAD = registerLayer('expr_head', 'Expression Head (64 → 7)', 'Heads', EXPR_DIM, TRUNK_DIM, true);
const L_POLICY_HEAD = registerLayer('policy_head', 'Action Policy Head (64 → 24)', 'Heads', ACTION_COUNT, TRUNK_DIM, true);
const L_EMOTION_HEAD = registerLayer('emotion_head', `Emotion Delta Head (64 → ${EMOTION_COUNT})`, 'Heads', EMOTION_COUNT, TRUNK_DIM, true);
const L_VALUE_HEAD = registerLayer('value_head', 'Value Critic Head (64 → 1)', 'Heads', 1, TRUNK_DIM, true);

// 5. Direct Interpretable Residual Synapses
const L_DIRECT_RIG = registerLayer('direct_rig', 'Direct Synapses → Rig (17 × 84)', 'Direct Synapses', RIG_DIM, SENSORY_DIM, false);
const L_DIRECT_EXPR = registerLayer('direct_expr', 'Direct Synapses → Expr (7 × 84)', 'Direct Synapses', EXPR_DIM, SENSORY_DIM, false);
const L_DIRECT_POLICY = registerLayer('direct_policy', 'Direct Synapses → Actions (24 × 84)', 'Direct Synapses', ACTION_COUNT, SENSORY_DIM, false);

export const TOTAL_PARAMS = _cursor; // ~66.6k trainable Float32 parameters (12-expert MoE + 30-emotion head)
export const NEURAL_LAYERS: ReadonlyArray<NeuralLayerDescriptor> = LAYERS_LIST;
export const NEURAL_LAYER_MAP: Record<string, NeuralLayerDescriptor> = Object.fromEntries(
  LAYERS_LIST.map((l) => [l.id, l]),
);

// ============================================================================
// Pure Math & Base64 Utilities
// ============================================================================
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sigmoid(x: number): number {
  if (x >= 15) return 0.9999997;
  if (x <= -15) return 0.0000003;
  return 1 / (1 + Math.exp(-x));
}

function silu(x: number): number {
  return x * sigmoid(x);
}

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function boxMuller(rand: () => number): number {
  const u1 = Math.max(1e-7, rand());
  const u2 = rand();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function float32ToBase64(arr: Float32Array): string {
  const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(bytes).toString('base64');
  }
  let bin = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

export function base64ToFloat32(b64: string, expectedLen: number): Float32Array | null {
  try {
    let bytes: Uint8Array;
    if (typeof Buffer !== 'undefined') {
      const buf = Buffer.from(b64, 'base64');
      bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    } else {
      const bin = atob(b64);
      bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) {
        bytes[i] = bin.charCodeAt(i);
      }
    }
    if (bytes.byteLength !== expectedLen * 4) return null;
    const aligned = new ArrayBuffer(bytes.byteLength);
    new Uint8Array(aligned).set(bytes);
    const out = new Float32Array(aligned);
    for (let i = 0; i < out.length; i++) {
      if (!Number.isFinite(out[i])) return null;
    }
    return out;
  } catch {
    return null;
  }
}

export function createDefaultActionPreferences(): Record<EmbodiedActionId, number> {
  const prefs = {} as Record<EmbodiedActionId, number>;
  for (const id of EMBODIED_ACTIONS) prefs[id] = 0;
  return prefs;
}

// ============================================================================
// Expert Prototype Signatures (used for distinct childhood specialist pretraining)
// Normalized [-1..1] targets for all 17 Rig + 7 Expression channels per Expert!
// ============================================================================
const EXPERT_RIG_PROTOTYPES: ReadonlyArray<readonly number[]> = [
  // E0: Bouncy / Playful (bright, lively bounce, wide hands, eager lean, fast stride)
  [0.08, -0.14, 0.22, 0.12, -0.06, -0.82, 0.36, -0.45, 0.0, 0.78, 0.56, -0.85, 0.48, 0.68, 0.22, 0.58, 0.42],
  // E1: Shy / Bashful (tucked chin, sideways shoulder, high gazeAvoidance, tucked hands, hesitant)
  [0.32, 0.44, -0.28, 0.55, 0.48, 0.88, -0.25, 0.22, 0.76, -0.55, -0.48, 0.58, -0.22, -0.78, -0.15, -0.42, 0.15],
  // E2: Lonely / Wistful (forward slump, drooping head, slow drifting stride, close quiet hands)
  [-0.1, 0.36, -0.12, -0.18, 0.26, 0.18, 0.22, 0.78, -0.1, -0.62, -0.58, 0.38, -0.42, -0.52, -0.08, -0.35, -0.46],
  // E3: Mischievous / Smug (cocked head, cheeky side-eye, asymmetric hands, jaunty stride)
  [-0.22, -0.1, -0.58, -0.52, -0.12, -0.52, 0.28, -0.38, -0.32, 0.42, 0.48, -0.45, 0.24, 0.34, 0.85, 0.42, 0.18],
  // E4: Dreamy / Drowsy (heavy floating sway, slow cadence, relaxed slow breath, droopy hands)
  [0.05, 0.52, 0.16, 0.04, 0.32, 0.25, 0.14, 0.42, 0.05, -0.78, -0.74, 0.42, -0.52, -0.24, 0.06, -0.55, -0.78],
  // E5: Quirky / Wildcard (eccentric tilt, sky glances, playful mid-walk pauses, odd hand orbits)
  [0.24, -0.42, 0.68, 0.42, -0.58, -0.22, 0.12, -0.18, 0.28, 0.28, 0.12, 0.52, 0.56, 0.44, -0.82, 0.65, 0.26],
  // E6: Tender / Affectionate (warm gentle lean-in, open hands, soft eyes on user, calm breath)
  [0.04, 0.08, 0.14, 0.02, 0.04, -0.76, 0.44, -0.18, 0.02, 0.18, -0.12, -0.42, 0.32, 0.24, 0.05, 0.15, -0.22],
  // E7: Proud / Confident (chin high, puffed chest, upright stance, jaunty buoyant stride)
  [-0.08, -0.32, -0.18, -0.14, -0.18, -0.64, -0.16, -0.76, -0.18, 0.54, 0.42, -0.72, 0.38, 0.54, 0.32, 0.48, 0.14],
  // E8: Curious / Observant (pronounced head tilt, alert lean, scanning eyes, poised hands)
  [0.14, -0.18, 0.52, 0.36, -0.22, -0.68, 0.42, -0.28, 0.12, 0.22, 0.18, -0.24, 0.28, 0.18, -0.34, 0.26, 0.12],
  // E9: Stubborn / Guarded (angled away, rigid upright posture, folded tight hands, sharp side glance)
  [-0.38, 0.12, -0.22, -0.62, 0.08, 0.68, -0.32, -0.34, 0.84, -0.26, -0.18, 0.46, -0.18, -0.64, 0.28, -0.28, 0.28],
  // E10: Awe / Starstruck (upward gaze, breathless stillness, floated lifted hands, wide wonder)
  [0.06, -0.46, 0.18, 0.08, -0.48, -0.58, 0.18, -0.32, 0.04, -0.12, -0.38, 0.32, 0.64, 0.46, 0.08, 0.34, -0.18],
  // E11: Serene / Grounded (composed balance, quiet poised hands, steady gentle rhythm)
  [0.0, 0.04, 0.06, 0.0, 0.02, -0.35, 0.08, -0.12, 0.0, -0.32, -0.36, -0.12, -0.12, -0.08, 0.02, -0.22, -0.54],
];

const EXPERT_EXPR_PROTOTYPES: ReadonlyArray<readonly number[]> = [
  // [eyelidDroop, eyeSquintHappy, browTilt, mouthCurve, mouthOpen, blushIntensity, blinkRateScale] (all normalized -1..1)
  [-0.82, 0.62, -0.1, 0.82, 0.12, 0.24, 0.22], // E0: Playful
  [-0.18, -0.55, -0.48, -0.12, -0.65, 0.92, 0.58], // E1: Shy / Bashful
  [0.45, -0.85, -0.78, -0.68, -0.68, -0.72, -0.42], // E2: Lonely / Wistful
  [0.28, -0.42, 0.55, 0.42, -0.72, -0.45, -0.18], // E3: Mischievous / Smug
  [0.88, -0.78, -0.22, -0.05, 0.32, -0.62, -0.76], // E4: Dreamy / Drowsy
  [-0.65, -0.28, 0.22, 0.28, 0.45, 0.12, 0.38], // E5: Quirky / Wildcard
  [-0.22, 0.46, -0.18, 0.68, -0.35, 0.72, -0.14], // E6: Tender / Affectionate
  [-0.36, 0.28, 0.36, 0.58, -0.45, 0.34, -0.08], // E7: Proud / Confident
  [-0.74, -0.12, 0.18, 0.08, -0.15, -0.12, 0.16], // E8: Curious / Observant
  [0.14, -0.72, 0.84, -0.58, -0.76, 0.32, -0.12], // E9: Stubborn / Guarded
  [-0.92, -0.08, -0.28, 0.36, 0.62, 0.42, -0.34], // E10: Awe / Starstruck
  [0.18, 0.16, -0.04, 0.34, -0.62, 0.08, -0.48], // E11: Serene / Grounded
];

// ============================================================================
// MiNeuralBrain: Continuous Mixture-of-Experts Rig & Emotion Engine
// ============================================================================
export class MiNeuralBrain {
  public readonly paramCount = TOTAL_PARAMS;
  public weights: Float32Array;
  public anchorWeights: Float32Array;
  public gruHidden: Float32Array;
  public drives: InternalDrives;
  public affective4D: AffectiveCore4D;
  public actionPreferences: Record<EmbodiedActionId, number>;
  public moeConfig: MoEControlConfig;
  public frozenLayers = new Set<string>();

  // 6-channel Ornstein-Uhlenbeck smooth stochastic drift process
  public ouNoise = new Float32Array(OU_CHANNELS);
  private ouRand = mulberry32(842911);

  public bootstrapped = false;
  public totalLearningUpdates = 0;
  public totalStepsLived = 0;
  public lastSeenTimestamp: number;
  public timeAwayOnReturnSec = 0;
  public actionCooldowns: Float32Array;

  // 5-step weight undo stack for the Weights Lab
  private undoStack: Float32Array[] = [];
  private eligibilityTraces: EligibilityEntry[] = [];

  // Zero-GC pre-allocated scratch buffers for sub-millisecond 30-60Hz ticks
  private gateHPre = new Float32Array(GATE_H_DIM);
  private gateHBuf = new Float32Array(GATE_H_DIM);
  private gateLogits = new Float32Array(EXPERT_COUNT);
  private gateRawProbs = new Float32Array(EXPERT_COUNT);
  private smoothedGateWeights = new Float32Array(EXPERT_COUNT);

  private expertHPre = Array.from({ length: EXPERT_COUNT }, () => new Float32Array(EXPERT_H_DIM));
  private expertHBuf = Array.from({ length: EXPERT_COUNT }, () => new Float32Array(EXPERT_H_DIM));
  private expertOuts = Array.from({ length: EXPERT_COUNT }, () => new Float32Array(EXPERT_OUT_DIM));

  private moeBlended = new Float32Array(EXPERT_OUT_DIM);
  private gruCatBuf = new Float32Array(GRU_IN_DIM);
  private zGateBuf = new Float32Array(GRU_DIM);
  private rGateBuf = new Float32Array(GRU_DIM);
  private hCandBuf = new Float32Array(GRU_DIM);
  private trunkInBuf = new Float32Array(TRUNK_IN_DIM);
  private trunkBuf = new Float32Array(TRUNK_DIM);

  private rigRawBuf = new Float32Array(RIG_DIM);
  private exprRawBuf = new Float32Array(EXPR_DIM);
  private policyLogitsBuf = new Float32Array(ACTION_COUNT);
  private policyProbsBuf = new Float32Array(ACTION_COUNT);
  private emotionLogitsBuf = new Float32Array(EMOTION_COUNT);
  private lastValue = 0;

  constructor(seed = 20260711) {
    this.weights = new Float32Array(TOTAL_PARAMS);
    this.anchorWeights = new Float32Array(TOTAL_PARAMS);
    this.gruHidden = new Float32Array(GRU_DIM);
    this.actionCooldowns = new Float32Array(ACTION_COUNT);
    this.drives = createDefaultDrives();
    this.affective4D = createDefaultAffective4D();
    this.actionPreferences = createDefaultActionPreferences();
    this.moeConfig = createDefaultMoEConfig();
    this.lastSeenTimestamp = Date.now();
    this.smoothedGateWeights.fill(1 / EXPERT_COUNT);
    this.initXavierWeights(seed);
    this.anchorWeights.set(this.weights);
  }

  private initXavierWeights(seed: number): void {
    const rand = mulberry32(seed);
    this.weights.fill(0);
    for (const layer of NEURAL_LAYERS) {
      // Keep Direct Synapses tiny at initialization so MoE experts & learned synapses shine cleanly
      const isDirect = layer.group === 'Direct Synapses';
      const gain = isDirect ? 0.04 : layer.group === 'Heads' ? 0.55 : 0.95;
      const limit = gain * Math.sqrt(6 / (layer.rows + layer.cols));
      const len = layer.rows * layer.cols;
      for (let i = 0; i < len; i++) {
        this.weights[layer.offset + i] = (rand() * 2 - 1) * limit;
      }
      if (layer.biasOffset !== null) {
        this.weights.fill(0, layer.biasOffset, layer.biasOffset + layer.biasLen);
      }
    }
    // Slight negative bias on GRU update gate preserves smooth temporal continuity
    this.weights.fill(-0.35, L_GRU_Z.bOff, L_GRU_Z.bOff + GRU_DIM);
  }

  /**
   * Advances the 6-channel Ornstein-Uhlenbeck smooth organic noise process.
   * Mean-reverting stochastic differential equation: dx = -theta * x * dt + sigma * sqrt(dt) * N(0,1)
   */
  public stepOuNoise(dtSec: number): void {
    const dt = clamp(dtSec, 0.001, 0.25);
    const speed = clamp(this.moeConfig.ouDriftSpeed, 0.15, 3.0);
    const amp = clamp(this.moeConfig.ouAmplitude, 0, 2.0);
    const sqrtDt = Math.sqrt(dt);

    for (let i = 0; i < OU_CHANNELS; i++) {
      // Slightly different natural frequencies per channel for organic non-repeating rhythms
      const theta = (0.42 + i * 0.17) * speed;
      const sigma = (0.58 + (i % 3) * 0.14) * Math.sqrt(speed) * amp;
      const prev = this.ouNoise[i];
      const next = prev - theta * prev * dt + sigma * sqrtDt * boxMuller(this.ouRand);
      this.ouNoise[i] = clamp(next, -2.0, 2.0);
    }
  }

  /**
   * Maps raw [-1..1] rig & expression head outputs to anatomically safe, cute 3D bounds
   * with strict NaN guards and configurable Body/Face expression intensity multipliers.
   */
  private decodeRigAndExpr(): {
    rig: NeuralRigChannels;
    expr: NeuralExpressionChannels;
    reflex: ReflexOutput;
  } {
    const bScale = clamp(this.moeConfig.bodyExpressionScale, 0, 2.2);
    const fScale = clamp(this.moeConfig.facialExpressionScale, 0, 2.2);
    const r = this.rigRawBuf;
    const e = this.exprRawBuf;

    // 17 Continuous Rig Channels (clamped safely even at 200% expression scale)
    const headYawOffset = clamp(r[0] * 0.36 * bScale, -0.45, 0.45);
    const headPitchOffset = clamp(r[1] * 0.26 * bScale, -0.3, 0.35);
    const headTiltRollZ = clamp(r[2] * 0.25 * bScale, -0.32, 0.32);
    const eyeDartX = clamp(r[3] * 0.65 * Math.max(0.5, fScale), -0.85, 0.85);
    const eyeDartY = clamp(r[4] * 0.48 * Math.max(0.5, fScale), -0.65, 0.65);
    const gazeAvoidance = clamp((r[5] * 0.5 + 0.5) * clamp(bScale * 0.85 + 0.15, 0, 1.4), 0, 1);

    const torsoLeanForward = clamp(r[6] * 0.2 * bScale, -0.24, 0.28);
    const torsoSlump = clamp((r[7] * 0.5 + 0.25) * 0.22 * bScale, -0.12, 0.25);
    const shoulderAngleAway = clamp(r[8] * 0.42 * bScale, -0.55, 0.55);
    const walkBounceAmp = clamp(1.0 + r[9] * 0.52 * bScale, 0.45, 1.75);
    const walkStrideCadence = clamp(1.0 + r[10] * 0.34 * bScale, 0.65, 1.45);
    const walkHesitation = clamp((r[11] * 0.5 + 0.5) * clamp(bScale, 0, 1.5), 0, 1);

    const handHeightOffset = clamp(r[12] * 0.14 * bScale, -0.16, 0.2);
    const handSpread = clamp(r[13] * 0.19 * bScale, -0.2, 0.26);
    const handAsymmetry = clamp(r[14] * 0.85 * bScale, -1, 1);
    const cloakSwayAmp = clamp(1.0 + r[15] * 0.58 * bScale, 0.4, 1.8);
    const breathSpeed = clamp(1.0 + r[16] * 0.48 * bScale, 0.55, 1.65);

    // 7 Continuous Procedural Facial Expression Channels
    const eyelidDroop = clamp(0.32 + e[0] * 0.48 * fScale, 0, 1);
    const eyeSquintHappy = clamp((e[1] * 0.5 + 0.35) * fScale, 0, 1);
    const browTilt = clamp(e[2] * 0.92 * fScale, -1, 1);
    const mouthCurve = clamp(e[3] * 0.92 * fScale, -1, 1);
    const mouthOpen = clamp((e[4] * 0.5 + 0.32) * 0.85 * fScale, 0, 1);
    const blushIntensity = clamp((e[5] * 0.5 + 0.35) * 0.95 * fScale, 0, 1);
    const blinkRateScale = clamp(1.0 + e[6] * 0.6 * fScale, 0.45, 1.85);

    const rig: NeuralRigChannels = {
      headYawOffset,
      headPitchOffset,
      headTiltRollZ,
      eyeDartX,
      eyeDartY,
      gazeAvoidance,
      torsoLeanForward,
      torsoSlump,
      shoulderAngleAway,
      walkBounceAmp,
      walkStrideCadence,
      walkHesitation,
      handHeightOffset,
      handSpread,
      handAsymmetry,
      cloakSwayAmp,
      breathSpeed,
    };

    const expr: NeuralExpressionChannels = {
      eyelidDroop,
      eyeSquintHappy,
      browTilt,
      mouthCurve,
      mouthOpen,
      blushIntensity,
      blinkRateScale,
    };

    const reflex: ReflexOutput = {
      gazeFinger: clamp(1 - gazeAvoidance * 0.7, 0.05, 0.95),
      gazeCamera: clamp(1 - gazeAvoidance, 0, 1),
      gazeShyAway: gazeAvoidance,
      gazeInterest: clamp(0.4 + Math.abs(eyeDartX) * 0.4, 0, 1),
      headTilt: headTiltRollZ,
      bodyLean: torsoLeanForward,
      speedScale: clamp(walkStrideCadence, 0.65, 1.35),
    };

    return { rig, expr, reflex };
  }

  /**
   * Computes final 6-expert gate blend respecting Auto vs Manual mode, Solo, Mute,
   * gateTemperature, and exponential temporal smoothing.
   */
  private computeGateWeights(input: Float32Array, applyTemporalSmoothing: boolean): Float32Array {
    const w = this.weights;
    const cfg = this.moeConfig;

    // 1. Always compute neural gate logits (needed for inspector & training)
    for (let i = 0; i < GATE_H_DIM; i++) {
      let sum = w[L_GATE_W1.bOff + i];
      const row = L_GATE_W1.wOff + i * SENSORY_DIM;
      for (let j = 0; j < SENSORY_DIM; j++) {
        sum += w[row + j] * input[j];
      }
      this.gateHPre[i] = sum;
      this.gateHBuf[i] = silu(sum);
    }

    const temp = clamp(cfg.gateTemperature, 0.2, 3.0);
    let maxLogit = -Infinity;
    for (let e = 0; e < EXPERT_COUNT; e++) {
      let sum = w[L_GATE_W2.bOff + e];
      const row2 = L_GATE_W2.wOff + e * GATE_H_DIM;
      for (let j = 0; j < GATE_H_DIM; j++) {
        sum += w[row2 + j] * this.gateHBuf[j];
      }
      // Direct interpretable residual synapses -> Gate
      const dRow = L_DIRECT_GATE.wOff + e * SENSORY_DIM;
      for (let j = 0; j < SENSORY_DIM; j++) {
        const xj = input[j];
        if (xj !== 0) sum += w[dRow + j] * xj;
      }
      this.gateLogits[e] = sum;
      const scaled = sum / temp;
      if (scaled > maxLogit) maxLogit = scaled;
    }

    let sumExp = 0;
    for (let e = 0; e < EXPERT_COUNT; e++) {
      const ex = Math.exp(clamp(this.gateLogits[e] / temp - maxLogit, -20, 20));
      this.gateRawProbs[e] = ex;
      sumExp += ex;
    }
    for (let e = 0; e < EXPERT_COUNT; e++) {
      this.gateRawProbs[e] /= sumExp || 1;
    }

    // 2. Apply Manual Override / Solo / Mute cleanly
    const target = new Float32Array(EXPERT_COUNT);
    if (cfg.soloExpert !== null && cfg.soloExpert >= 0 && cfg.soloExpert < EXPERT_COUNT) {
      target.fill(0);
      target[cfg.soloExpert] = 1;
    } else if (cfg.gateMode === 'manual') {
      let sum = 0;
      for (let e = 0; e < EXPERT_COUNT; e++) {
        const val = cfg.mutedExperts[e] ? 0 : Math.max(0, cfg.manualExpertWeights[e]);
        target[e] = val;
        sum += val;
      }
      if (sum > 1e-6) {
        for (let e = 0; e < EXPERT_COUNT; e++) target[e] /= sum;
      } else {
        target.fill(1 / EXPERT_COUNT);
      }
    } else {
      let sum = 0;
      for (let e = 0; e < EXPERT_COUNT; e++) {
        const val = cfg.mutedExperts[e] ? 0 : this.gateRawProbs[e];
        target[e] = val;
        sum += val;
      }
      if (sum > 1e-6) {
        for (let e = 0; e < EXPERT_COUNT; e++) target[e] /= sum;
      } else {
        target.fill(1 / EXPERT_COUNT);
      }
    }

    if (applyTemporalSmoothing) {
      const smooth = clamp(cfg.gateSmoothing, 0.05, 0.96);
      // Faster response when user is soloing/manually adjusting sliders in Lab
      const effSmooth = cfg.soloExpert !== null || cfg.gateMode === 'manual' ? Math.min(smooth, 0.35) : smooth;
      for (let e = 0; e < EXPERT_COUNT; e++) {
        this.smoothedGateWeights[e] =
          this.smoothedGateWeights[e] * effSmooth + target[e] * (1 - effSmooth);
      }
      return this.smoothedGateWeights;
    }

    return target;
  }

  /**
   * Full MoE Forward Pass:
   * Sensory(84) -> Gate(6) + 6 Specialist Experts(24 each) -> Blended MoE(24)
   *             -> GRU(32) -> Shared Trunk(64) -> Rig(17), Expr(7), Policy(23), Emotion(18), Value(1)
   * Executes in ~0.35-0.75ms in V8 with zero large heap allocations.
   */
  public forward(
    input: Float32Array,
    updateRecurrentState = true,
    smoothGate = true,
  ): NeuralForwardResult {
    const w = this.weights;

    // 1. Gating Network -> [w0..w5]
    const expertWeights = this.computeGateWeights(input, smoothGate);

    // 2. Run all 6 Specialist Neural Experts & blend outputs smoothly
    const blended = this.moeBlended;
    blended.fill(0);

    for (let e = 0; e < EXPERT_COUNT; e++) {
      const ew = expertWeights[e];
      // Skip completely muted experts when not training (massive speedup + crisp Solo!)
      if (!updateRecurrentState && ew < 1e-4 && smoothGate) continue;

      const l1 = L_EXPERT_W1[e];
      const l2 = L_EXPERT_W2[e];
      const hPre = this.expertHPre[e];
      const hBuf = this.expertHBuf[e];
      const outBuf = this.expertOuts[e];

      for (let i = 0; i < EXPERT_H_DIM; i++) {
        let sum = w[l1.bOff + i];
        const row = l1.wOff + i * SENSORY_DIM;
        for (let j = 0; j < SENSORY_DIM; j++) {
          sum += w[row + j] * input[j];
        }
        hPre[i] = sum;
        hBuf[i] = silu(sum);
      }

      for (let i = 0; i < EXPERT_OUT_DIM; i++) {
        let sum = w[l2.bOff + i];
        const row = l2.wOff + i * EXPERT_H_DIM;
        for (let j = 0; j < EXPERT_H_DIM; j++) {
          sum += w[row + j] * hBuf[j];
        }
        const act = Math.tanh(sum);
        outBuf[i] = act;
        blended[i] += ew * act;
      }
    }

    // 3. Recurrent Memory GRU(24 -> 32)
    const hPrev = this.gruHidden;
    const cat = this.gruCatBuf;
    cat.set(blended, 0);
    cat.set(hPrev, EXPERT_OUT_DIM);

    const zGate = this.zGateBuf;
    const rGate = this.rGateBuf;
    const hCand = this.hCandBuf;

    for (let i = 0; i < GRU_DIM; i++) {
      let sz = w[L_GRU_Z.bOff + i];
      let sr = w[L_GRU_R.bOff + i];
      const rowZ = L_GRU_Z.wOff + i * GRU_IN_DIM;
      const rowR = L_GRU_R.wOff + i * GRU_IN_DIM;
      for (let j = 0; j < GRU_IN_DIM; j++) {
        const xj = cat[j];
        sz += w[rowZ + j] * xj;
        sr += w[rowR + j] * xj;
      }
      zGate[i] = sigmoid(sz);
      rGate[i] = sigmoid(sr);
    }

    for (let i = 0; i < GRU_DIM; i++) {
      let sh = w[L_GRU_H.bOff + i];
      const rowH = L_GRU_H.wOff + i * GRU_IN_DIM;
      for (let j = 0; j < EXPERT_OUT_DIM; j++) {
        sh += w[rowH + j] * blended[j];
      }
      for (let j = 0; j < GRU_DIM; j++) {
        sh += w[rowH + EXPERT_OUT_DIM + j] * (rGate[j] * hPrev[j]);
      }
      const cand = Math.tanh(sh);
      const nextH = (1 - zGate[i]) * hPrev[i] + zGate[i] * cand;
      if (updateRecurrentState) {
        hPrev[i] = nextH;
      }
      hCand[i] = nextH;
    }

    // 4. Shared MoE Policy & Rig Trunk: Dense(56 -> 64) + tanh
    this.trunkInBuf.set(blended, 0);
    this.trunkInBuf.set(hCand, EXPERT_OUT_DIM);
    const trunk = this.trunkBuf;
    for (let i = 0; i < TRUNK_DIM; i++) {
      let sum = w[L_TRUNK.bOff + i];
      const row = L_TRUNK.wOff + i * TRUNK_IN_DIM;
      for (let j = 0; j < TRUNK_IN_DIM; j++) {
        sum += w[row + j] * this.trunkInBuf[j];
      }
      trunk[i] = Math.tanh(sum);
    }

    // 5a. Continuous Rig Head (17) + Direct Synapses
    for (let i = 0; i < RIG_DIM; i++) {
      let sum = w[L_RIG_HEAD.bOff + i];
      const row = L_RIG_HEAD.wOff + i * TRUNK_DIM;
      for (let j = 0; j < TRUNK_DIM; j++) {
        sum += w[row + j] * trunk[j];
      }
      const dRow = L_DIRECT_RIG.wOff + i * SENSORY_DIM;
      for (let j = 0; j < SENSORY_DIM; j++) {
        const xj = input[j];
        if (xj !== 0) sum += w[dRow + j] * xj;
      }
      this.rigRawBuf[i] = Math.tanh(sum);
    }

    // 5b. Procedural Expression Head (7) + Direct Synapses
    for (let i = 0; i < EXPR_DIM; i++) {
      let sum = w[L_EXPR_HEAD.bOff + i];
      const row = L_EXPR_HEAD.wOff + i * TRUNK_DIM;
      for (let j = 0; j < TRUNK_DIM; j++) {
        sum += w[row + j] * trunk[j];
      }
      const dRow = L_DIRECT_EXPR.wOff + i * SENSORY_DIM;
      for (let j = 0; j < SENSORY_DIM; j++) {
        const xj = input[j];
        if (xj !== 0) sum += w[dRow + j] * xj;
      }
      this.exprRawBuf[i] = Math.tanh(sum);
    }

    // 5c. Action Policy Head (23) + Direct Synapses + Cooldown penalty
    let maxPol = -Infinity;
    for (let i = 0; i < ACTION_COUNT; i++) {
      let sum = w[L_POLICY_HEAD.bOff + i];
      const row = L_POLICY_HEAD.wOff + i * TRUNK_DIM;
      for (let j = 0; j < TRUNK_DIM; j++) {
        sum += w[row + j] * trunk[j];
      }
      const dRow = L_DIRECT_POLICY.wOff + i * SENSORY_DIM;
      for (let j = 0; j < SENSORY_DIM; j++) {
        const xj = input[j];
        if (xj !== 0) sum += w[dRow + j] * xj;
      }
      const penalized = sum - this.actionCooldowns[i] * 2.1;
      this.policyLogitsBuf[i] = penalized;
      if (penalized > maxPol) maxPol = penalized;
    }
    let sumPol = 0;
    for (let i = 0; i < ACTION_COUNT; i++) {
      const ex = Math.exp(clamp(this.policyLogitsBuf[i] - maxPol, -25, 25));
      this.policyProbsBuf[i] = ex;
      sumPol += ex;
    }
    for (let i = 0; i < ACTION_COUNT; i++) {
      this.policyProbsBuf[i] /= sumPol || 1;
    }

    // 5d. 18-Emotion Affinity Head
    for (let i = 0; i < EMOTION_COUNT; i++) {
      let sum = w[L_EMOTION_HEAD.bOff + i];
      const row = L_EMOTION_HEAD.wOff + i * TRUNK_DIM;
      for (let j = 0; j < TRUNK_DIM; j++) {
        sum += w[row + j] * trunk[j];
      }
      this.emotionLogitsBuf[i] = Math.tanh(sum) * 1.4;
    }

    // 5e. Value Critic Head V(s)
    let val = w[L_VALUE_HEAD.bOff];
    for (let j = 0; j < TRUNK_DIM; j++) {
      val += w[L_VALUE_HEAD.wOff + j] * trunk[j];
    }
    this.lastValue = Math.tanh(val) * 2.0;

    if (updateRecurrentState) {
      this.totalStepsLived += 1;
    }

    const { rig, expr, reflex } = this.decodeRigAndExpr();

    return {
      expertWeights,
      rig,
      expr,
      reflex,
      actionProbs: this.policyProbsBuf,
      emotionLogits: this.emotionLogitsBuf,
      value: this.lastValue,
    };
  }

  public sampleAction(
    probs: Float32Array,
    temperature = 0.85,
    availableMask?: boolean[],
    actionBoosts?: Partial<Record<EmbodiedActionId, number>>,
  ): { index: number; action: EmbodiedActionId; prob: number } {
    const temp = Math.max(0.15, temperature);
    const adjusted = new Float32Array(ACTION_COUNT);
    let maxLog = -Infinity;
    for (let i = 0; i < ACTION_COUNT; i++) {
      if (availableMask && !availableMask[i]) {
        adjusted[i] = -1e9;
        continue;
      }
      const boost = actionBoosts?.[EMBODIED_ACTIONS[i]] ?? 0;
      const lp = (Math.log(Math.max(1e-7, probs[i])) + boost) / temp;
      adjusted[i] = lp;
      if (lp > maxLog) maxLog = lp;
    }

    let sum = 0;
    for (let i = 0; i < ACTION_COUNT; i++) {
      if (adjusted[i] < -1e8) {
        adjusted[i] = 0;
      } else {
        adjusted[i] = Math.exp(adjusted[i] - maxLog);
        sum += adjusted[i];
      }
    }

    let r = Math.random() * (sum || 1);
    let chosen = 0;
    for (let i = 0; i < ACTION_COUNT; i++) {
      r -= adjusted[i];
      if (r <= 0) {
        chosen = i;
        break;
      }
    }
    this.actionCooldowns[chosen] = 1.0;
    return {
      index: chosen,
      action: EMBODIED_ACTIONS[chosen],
      prob: probs[chosen],
    };
  }

  public decayCooldowns(dtSec: number): void {
    const decay = Math.exp(-dtSec / 18);
    for (let i = 0; i < ACTION_COUNT; i++) {
      this.actionCooldowns[i] *= decay;
      if (this.actionCooldowns[i] < 0.01) this.actionCooldowns[i] = 0;
    }
  }

  public recordEligibilityTrace(
    actionIndex: number,
    probs: Float32Array,
    valueEstimate: number,
    inputSnapshot?: Float32Array,
  ): void {
    for (const tr of this.eligibilityTraces) tr.traceWeight *= 0.62;
    this.eligibilityTraces.push({
      actionIndex,
      trunkSnapshot: new Float32Array(this.trunkBuf),
      inputSnapshot: inputSnapshot ? new Float32Array(inputSnapshot) : new Float32Array(SENSORY_DIM),
      probsSnapshot: new Float32Array(probs),
      valueEstimate,
      traceWeight: 1.0,
      timestamp: Date.now(),
    });
    if (this.eligibilityTraces.length > 6) this.eligibilityTraces.shift();
  }

  /**
   * Online Actor-Critic Update with Eligibility Traces + Elastic Weight Anchor regularization.
   * Respects any layer the user has Frozen in the Weights Lab!
   */
  public applyReward(reward: number, explicitAction?: EmbodiedActionId): void {
    const r = clamp(reward, -1.5, 1.5);
    const lrPolicy = 0.032;
    const lrValue = 0.024;
    const lrDirect = 0.012;
    const elasticLambda = 0.0014;
    const w = this.weights;
    const anchor = this.anchorWeights;

    const policyFrozen = this.frozenLayers.has('policy_head');
    const valueFrozen = this.frozenLayers.has('value_head');
    const directPolicyFrozen = this.frozenLayers.has('direct_policy');

    if (explicitAction) {
      const idx = EMBODIED_ACTIONS.indexOf(explicitAction);
      if (idx >= 0) {
        this.actionPreferences[explicitAction] = clamp(
          (this.actionPreferences[explicitAction] ?? 0) + r * 0.22,
          -3.0,
          3.0,
        );
        const alreadyInTrace = this.eligibilityTraces.some(
          (t) => t.actionIndex === idx && Date.now() - t.timestamp < 8000,
        );
        if (!alreadyInTrace) {
          this.recordEligibilityTrace(idx, this.policyProbsBuf, this.lastValue);
        }
      }
    }

    const now = Date.now();
    for (const tr of this.eligibilityTraces) {
      const ageSec = (now - tr.timestamp) / 1000;
      if (ageSec > 45) continue;
      const timeFactor = Math.exp(-ageSec / 18) * tr.traceWeight;
      const advantage = clamp(r - tr.valueEstimate * 0.35, -1.5, 1.5);
      const stepScale = advantage * timeFactor;

      if (!policyFrozen) {
        for (let a = 0; a < ACTION_COUNT; a++) {
          const grad = (a === tr.actionIndex ? 1 : 0) - tr.probsSnapshot[a];
          const rowOff = L_POLICY_HEAD.wOff + a * TRUNK_DIM;
          for (let j = 0; j < TRUNK_DIM; j++) {
            const wi = rowOff + j;
            const delta = lrPolicy * stepScale * grad * tr.trunkSnapshot[j];
            const pull = elasticLambda * (anchor[wi] - w[wi]);
            w[wi] = clamp(w[wi] + delta + pull, -4.5, 4.5);
          }
          const bi = L_POLICY_HEAD.bOff + a;
          w[bi] = clamp(w[bi] + lrPolicy * stepScale * grad + elasticLambda * (anchor[bi] - w[bi]), -4.0, 4.0);
        }
      }

      if (!directPolicyFrozen) {
        const a = tr.actionIndex;
        const dRow = L_DIRECT_POLICY.wOff + a * SENSORY_DIM;
        for (let j = 0; j < SENSORY_DIM; j++) {
          const xj = tr.inputSnapshot[j];
          if (Math.abs(xj) < 0.05) continue;
          const wi = dRow + j;
          w[wi] = clamp(w[wi] + lrDirect * stepScale * xj + elasticLambda * (anchor[wi] - w[wi]), -5.0, 5.0);
        }
      }

      if (!valueFrozen) {
        const tdErr = clamp(r - tr.valueEstimate, -1.5, 1.5);
        for (let j = 0; j < TRUNK_DIM; j++) {
          const vi = L_VALUE_HEAD.wOff + j;
          w[vi] = clamp(w[vi] + lrValue * tdErr * timeFactor * tr.trunkSnapshot[j], -3.5, 3.5);
        }
        w[L_VALUE_HEAD.bOff] = clamp(w[L_VALUE_HEAD.bOff] + lrValue * tdErr * timeFactor, -2.5, 2.5);
      }

      const actId = EMBODIED_ACTIONS[tr.actionIndex];
      this.actionPreferences[actId] = clamp(
        (this.actionPreferences[actId] ?? 0) + r * 0.14 * timeFactor,
        -3.0,
        3.0,
      );
    }

    // Drive evolution from lived reward
    if (r > 0) {
      this.drives.trust = clamp(this.drives.trust + r * 0.032, 0.05, 0.99);
      this.drives.attachment = clamp(this.drives.attachment + r * 0.025, 0.05, 0.99);
      this.drives.shyness = clamp(this.drives.shyness - r * 0.024, 0.04, 0.96);
      this.drives.loneliness = clamp(this.drives.loneliness - r * 0.045, 0.02, 0.98);
      this.drives.overstimulation = clamp(this.drives.overstimulation - r * 0.03, 0.02, 0.96);
    } else {
      this.drives.trust = clamp(this.drives.trust + r * 0.022, 0.05, 0.99);
      this.drives.shyness = clamp(this.drives.shyness - r * 0.024, 0.04, 0.96);
      this.drives.patience = clamp(this.drives.patience + r * 0.055, 0.05, 0.99);
      this.drives.overstimulation = clamp(this.drives.overstimulation - r * 0.045, 0.02, 0.96);
    }

    this.totalLearningUpdates += 1;
  }

  // ============================================================================
  // Childhood Bootstrap Pre-Training (6 Distinct Experts + Gate Load Balancing)
  // ============================================================================
  private trainBootstrapSample(
    input: Float32Array,
    targetExpertIdx: number,
    targetActionIdx: number,
    targetEmotionIdx: number,
    targetValue: number,
    targetRig: readonly number[],
    targetExpr: readonly number[],
    lr: number,
    expertUsageRunning: Float32Array,
  ): void {
    const res = this.forward(input, false, false);
    const w = this.weights;
    const trunk = this.trunkBuf;
    const probs = res.actionProbs;

    const trunkGrad = new Float32Array(TRUNK_DIM);

    // 1. Policy Head + Direct Policy Skip
    for (let i = 0; i < ACTION_COUNT; i++) {
      const g = (i === targetActionIdx ? 1 : 0) - probs[i];
      const row = L_POLICY_HEAD.wOff + i * TRUNK_DIM;
      for (let j = 0; j < TRUNK_DIM; j++) {
        trunkGrad[j] += g * w[row + j];
        w[row + j] += lr * g * trunk[j];
      }
      w[L_POLICY_HEAD.bOff + i] += lr * g;

      // Sparse direct synapse shaping for salient instincts
      if (Math.abs(g) > 0.02) {
        const dRow = L_DIRECT_POLICY.wOff + i * SENSORY_DIM;
        const stepD = lr * 0.14 * g;
        for (let k = 30; k < SENSORY_DIM; k++) {
          const xk = input[k];
          if (xk !== 0) w[dRow + k] += stepD * xk;
        }
      }
    }

    // 2. Continuous Rig Head (17 channels)
    for (let i = 0; i < RIG_DIM; i++) {
      const y = this.rigRawBuf[i];
      const g = (targetRig[i] - y) * (1 - y * y) * 0.85;
      const row = L_RIG_HEAD.wOff + i * TRUNK_DIM;
      for (let j = 0; j < TRUNK_DIM; j++) {
        trunkGrad[j] += 0.55 * g * w[row + j];
        w[row + j] += lr * 0.9 * g * trunk[j];
      }
      w[L_RIG_HEAD.bOff + i] += lr * 0.7 * g;
    }

    // 3. Procedural Expression Head (7 channels)
    for (let i = 0; i < EXPR_DIM; i++) {
      const y = this.exprRawBuf[i];
      const g = (targetExpr[i] - y) * (1 - y * y) * 0.9;
      const row = L_EXPR_HEAD.wOff + i * TRUNK_DIM;
      for (let j = 0; j < TRUNK_DIM; j++) {
        trunkGrad[j] += 0.55 * g * w[row + j];
        w[row + j] += lr * 0.9 * g * trunk[j];
      }
      w[L_EXPR_HEAD.bOff + i] += lr * 0.7 * g;
    }

    // 4. 18-Emotion Head
    for (let i = 0; i < EMOTION_COUNT; i++) {
      const tgt = i === targetEmotionIdx ? 1.15 : -0.12;
      const g = clamp(tgt - this.emotionLogitsBuf[i], -1.2, 1.2) * 0.45;
      const row = L_EMOTION_HEAD.wOff + i * TRUNK_DIM;
      for (let j = 0; j < TRUNK_DIM; j++) {
        w[row + j] += lr * 0.55 * g * trunk[j];
      }
      w[L_EMOTION_HEAD.bOff + i] += lr * 0.5 * g;
    }

    // 5. Value Head
    const gVal = clamp(targetValue - res.value, -1.5, 1.5);
    for (let j = 0; j < TRUNK_DIM; j++) {
      w[L_VALUE_HEAD.wOff + j] += lr * 0.45 * gVal * trunk[j];
    }
    w[L_VALUE_HEAD.bOff] += lr * 0.45 * gVal;

    // 6. Backprop through Shared Trunk -> MoE Blended Expert Latent
    const blendedGrad = new Float32Array(EXPERT_OUT_DIM);
    for (let i = 0; i < TRUNK_DIM; i++) {
      const dPre = clamp(trunkGrad[i] * (1 - trunk[i] * trunk[i]), -1.2, 1.2);
      const row = L_TRUNK.wOff + i * TRUNK_IN_DIM;
      for (let j = 0; j < EXPERT_OUT_DIM; j++) {
        blendedGrad[j] += dPre * w[row + j];
        w[row + j] += lr * 0.65 * dPre * this.trunkInBuf[j];
      }
      for (let j = EXPERT_OUT_DIM; j < TRUNK_IN_DIM; j++) {
        w[row + j] += lr * 0.25 * dPre * this.trunkInBuf[j];
      }
      w[L_TRUNK.bOff + i] += lr * 0.55 * dPre;
    }

    // 7. Train the active Specialist Expert (targetExpertIdx) sharply so each of the 6 experts
    // develops its own unmistakable motion & expression signature!
    const eIdx = targetExpertIdx;
    const l1 = L_EXPERT_W1[eIdx];
    const l2 = L_EXPERT_W2[eIdx];
    const eOut = this.expertOuts[eIdx];
    const eH = this.expertHBuf[eIdx];
    const eHPre = this.expertHPre[eIdx];
    const eHGrad = new Float32Array(EXPERT_H_DIM);

    const slotWidth = Math.max(1, Math.floor(EXPERT_OUT_DIM / EXPERT_COUNT));
    for (let i = 0; i < EXPERT_OUT_DIM; i++) {
      // Orthogonalize each expert's latent slot slightly so all 12 experts stay genuinely distinct
      const slotCenter = eIdx * slotWidth <= i && i < (eIdx + 1) * slotWidth ? 0.55 : 0;
      const dOut = clamp(blendedGrad[i] + (slotCenter - eOut[i]) * 0.14, -1.2, 1.2) * (1 - eOut[i] * eOut[i]);
      const row2 = l2.wOff + i * EXPERT_H_DIM;
      for (let j = 0; j < EXPERT_H_DIM; j++) {
        eHGrad[j] += dOut * w[row2 + j];
        w[row2 + j] += lr * 0.72 * dOut * eH[j];
      }
      w[l2.bOff + i] += lr * 0.62 * dOut;
    }

    const lrE1 = lr * 0.26;
    for (let i = 0; i < EXPERT_H_DIM; i++) {
      const g1 = eHGrad[i];
      if (Math.abs(g1) < 1e-4) continue;
      const pre = eHPre[i];
      const sig = sigmoid(pre);
      const dSilu = sig * (1 + pre * (1 - sig));
      const dPre = clamp(g1 * dSilu, -0.8, 0.8) * lrE1;
      const row1 = l1.wOff + i * SENSORY_DIM;
      for (let k = 0; k < SENSORY_DIM; k++) {
        const xk = input[k];
        if (xk !== 0) w[row1 + k] += dPre * xk;
      }
      w[l1.bOff + i] += dPre;
    }

    // 8. Train Gating Network with Load-Balancing Regularizer (prevents expert collapse!)
    const gateHGrad = new Float32Array(GATE_H_DIM);
    for (let e = 0; e < EXPERT_COUNT; e++) {
      expertUsageRunning[e] = expertUsageRunning[e] * 0.992 + this.gateRawProbs[e] * 0.008;
      // Load balance pressure pushes under-used experts up and over-used experts down
      const loadBal = (1 / EXPERT_COUNT - expertUsageRunning[e]) * 0.45;
      const g = (e === targetExpertIdx ? 1 : 0) - this.gateRawProbs[e] + loadBal;
      const row2 = L_GATE_W2.wOff + e * GATE_H_DIM;
      for (let j = 0; j < GATE_H_DIM; j++) {
        gateHGrad[j] += g * w[row2 + j];
        w[row2 + j] += lr * 0.65 * g * this.gateHBuf[j];
      }
      w[L_GATE_W2.bOff + e] += lr * 0.5 * g;

      // Train clean direct synapses from touch/camera/environment/drives/OU to gate
      const dRow = L_DIRECT_GATE.wOff + e * SENSORY_DIM;
      const stepDG = lr * 0.08 * g;
      for (let k = 30; k < SENSORY_DIM; k++) {
        const xk = input[k];
        if (xk !== 0) w[dRow + k] += stepDG * xk;
      }
    }

    const lrG1 = lr * 0.2;
    for (let i = 0; i < GATE_H_DIM; i++) {
      const g1 = gateHGrad[i];
      if (Math.abs(g1) < 1e-4) continue;
      const pre = this.gateHPre[i];
      const sig = sigmoid(pre);
      const dSilu = sig * (1 + pre * (1 - sig));
      const dPre = clamp(g1 * dSilu, -0.8, 0.8) * lrG1;
      const row1 = L_GATE_W1.wOff + i * SENSORY_DIM;
      for (let k = 0; k < SENSORY_DIM; k++) {
        const xk = input[k];
        if (xk !== 0) w[row1 + k] += dPre * xk;
      }
      w[L_GATE_W1.bOff + i] += dPre;
    }
  }

  private sampleBootstrapScenario(
    rand: () => number,
    outInput: Float32Array,
  ): {
    expertIdx: number;
    actionIdx: number;
    emotionIdx: number;
    value: number;
    rig: number[];
    expr: number[];
  } {
    outInput.fill(0);
    // Proprioception
    outInput[0] = (rand() * 2 - 1) * 0.6;
    outInput[1] = (rand() * 2 - 1) * 0.6;
    outInput[2] = clamp(Math.hypot(outInput[0], outInput[1]), 0, 1);
    outInput[5] = Math.sin(rand() * Math.PI * 2);
    outInput[6] = Math.cos(rand() * Math.PI * 2);
    for (let k = 8; k < 30; k += 2) {
      outInput[k] = 0.2 + rand() * 0.7;
      outInput[k + 1] = rand() * 2 - 1;
    }

    // Default calm midday state
    let hour = 11 + rand() * 5;
    let ambientLight = 0.9;
    let weather: number = rand() < 0.22 ? 1 : 0;
    let lampOn = 0;
    let wearHat = rand() < 0.35 ? 1 : 0;
    let isDrawing = 0;

    let energy = 0.68 + rand() * 0.2;
    let curiosity = 0.55 + rand() * 0.25;
    let loneliness = 0.25 + rand() * 0.25;
    let trust = 0.45 + rand() * 0.25;
    let shyness = 0.32 + rand() * 0.25;
    let playfulness = 0.48 + rand() * 0.25;
    let patience = 0.8 + rand() * 0.15;
    let attachment = 0.45 + rand() * 0.2;
    let overstim = 0.1 + rand() * 0.15;

    let valence = 0.15;
    let arousal = 0.48;
    let social = 0.2;
    let mischief = 0.25;

    // 6-ch OU smooth noise
    for (let k = 0; k < OU_CHANNELS; k++) {
      outInput[OU_OFFSET + k] = (rand() * 2 - 1) * 0.9;
    }

    let expertIdx = 0;
    let action: EmbodiedActionId = 'interact_tree';
    let emotion: MiEmotionId = 'curious';
    let value = 0.2;

    const bucket = Math.floor(rand() * 20);
    switch (bucket) {
      case 0: // Dusk & lamp off -> interact_lamp + Cozy/Dreamy
        hour = 19.5 + rand() * 3.0;
        ambientLight = 0.12 + rand() * 0.2;
        lampOn = 0;
        expertIdx = 4;
        action = 'interact_lamp';
        emotion = 'cozy';
        value = 0.55;
        valence = 0.25;
        arousal = 0.28;
        break;
      case 1: // Drizzle & no hat -> toggle_beret + Quirky/Curious
        weather = 2;
        wearHat = 0;
        expertIdx = 5;
        action = 'toggle_beret';
        emotion = 'curious';
        value = 0.48;
        break;
      case 2: // Gentle head pat -> emote_affection + E6 Tender
        outInput[37] = 0.72 + rand() * 0.28;
        trust = 0.4 + rand() * 0.5;
        attachment = 0.4 + rand() * 0.45;
        shyness = 0.15 + rand() * 0.4;
        valence = 0.3 + rand() * 0.55;
        arousal = 0.48 + rand() * 0.22;
        social = 0.25 + rand() * 0.6;
        expertIdx = 6;
        action = 'emote_affection';
        emotion = rand() < 0.55 ? 'tender' : 'affectionate';
        value = 0.92;
        break;
      case 3: // Rapid poke -> emote_pout + E9 Stubborn/Guarded (works across varied baseline drives!)
        outInput[43] = 0.75 + rand() * 0.25;
        patience = 0.08 + rand() * 0.28;
        overstim = 0.1 + rand() * 0.85;
        valence = -0.6 + rand() * 0.95;
        arousal = 0.45 + rand() * 0.35;
        social = -0.7 + rand() * 1.0;
        mischief = 0.2 + rand() * 0.45;
        expertIdx = 9;
        action = 'emote_pout';
        emotion = rand() < 0.55 ? 'pouty' : 'tsundere';
        value = -0.75;
        break;
      case 4: // User drawing -> watch_user_drawing + E10 Awe/Starstruck
        isDrawing = 1;
        curiosity = 0.82 + rand() * 0.16;
        valence = 0.62;
        arousal = 0.76;
        social = 0.52;
        expertIdx = 10;
        action = 'watch_user_drawing';
        emotion = rand() < 0.55 ? 'awe_struck' : 'starry_eyed';
        value = 0.68;
        break;
      case 5: // Shy & close zoom -> step_back_shy + E1 Shy/Bashful
        outInput[30] = 0.78 + rand() * 0.22;
        outInput[31] = 0.85 + rand() * 0.15;
        outInput[32] = 0.45 + rand() * 0.5;
        shyness = 0.74 + rand() * 0.24;
        trust = 0.15 + rand() * 0.22;
        valence = 0.08;
        arousal = 0.74;
        social = -0.82;
        expertIdx = 1;
        action = 'step_back_shy';
        emotion = 'bashful_flustered';
        value = -0.15;
        break;
      case 6: // High shyness general -> E1 Shy
        shyness = 0.72 + rand() * 0.25;
        trust = 0.2 + rand() * 0.2;
        social = -0.68;
        arousal = 0.48;
        expertIdx = 1;
        action = 'peer_horizon_edge';
        emotion = 'shy';
        value = 0.05;
        break;
      case 7: // High loneliness -> sit_bench / leave_quiet_note + E2 Lonely/Wistful/Melancholy
        loneliness = 0.74 + rand() * 0.24;
        outInput[60] = 0.72 + rand() * 0.28;
        valence = -0.55;
        arousal = 0.24;
        social = 0.28;
        expertIdx = 2;
        action = rand() < 0.55 ? 'sit_bench' : 'leave_quiet_note';
        emotion = rand() < 0.45 ? 'lonely' : rand() < 0.75 ? 'wistful' : 'melancholy';
        value = -0.22;
        break;
      case 8: // High playfulness / bouncy -> E0 Playful
        playfulness = 0.78 + rand() * 0.2;
        energy = 0.78 + rand() * 0.2;
        trust = 0.65 + rand() * 0.25;
        shyness = 0.15 + rand() * 0.15;
        valence = 0.85;
        arousal = 0.84;
        social = 0.75;
        expertIdx = 0;
        action = rand() < 0.5 ? 'spawn_favorite_toy' : 'kick_ball';
        emotion = rand() < 0.55 ? 'joyful_giddy' : 'giggling';
        value = 0.72;
        break;
      case 9: // High mischief / smug -> E3 Mischievous
        playfulness = 0.72 + rand() * 0.22;
        mischief = 0.78 + rand() * 0.2;
        shyness = 0.1 + rand() * 0.15;
        valence = 0.42;
        arousal = 0.68;
        social = 0.35;
        expertIdx = 3;
        action = rand() < 0.5 ? 'interact_tree' : 'kick_ball';
        emotion = rand() < 0.4 ? 'mischievous' : rand() < 0.75 ? 'smug' : 'playful_cheeky';
        value = 0.52;
        break;
      case 10: // Late night / low energy -> idle_rest_nap + E4 Dreamy/Drowsy
        hour = 22.8 + rand() * 4.0;
        if (hour >= 24) hour -= 24;
        ambientLight = 0.08 + rand() * 0.15;
        energy = 0.08 + rand() * 0.24;
        valence = 0.05;
        arousal = 0.08;
        expertIdx = 4;
        action = 'idle_rest_nap';
        emotion = 'sleepy_drowsy';
        value = 0.28;
        break;
      case 11: // Quirky wildcard / strong OU noise -> E5 Quirky
        outInput[OU_OFFSET + 0] = (rand() > 0.5 ? 1 : -1) * (0.95 + rand() * 0.5);
        outInput[OU_OFFSET + 2] = (rand() > 0.5 ? 1 : -1) * (0.9 + rand() * 0.5);
        curiosity = 0.76 + rand() * 0.22;
        mischief = 0.55 + rand() * 0.3;
        arousal = 0.75;
        expertIdx = 5;
        action = rand() < 0.5 ? 'interact_sun' : 'peer_horizon_edge';
        emotion = 'restless';
        value = 0.42;
        break;
      case 12: // Floor tap -> follow_floor_tap + E0 Playful
        outInput[44] = 0.85 + rand() * 0.15;
        trust = 0.55 + rand() * 0.3;
        expertIdx = 0;
        action = 'follow_floor_tap';
        emotion = 'happy';
        value = 0.58;
        break;
      case 13: // Warm attached close approach / body hold -> approach_camera + E6 Tender
        trust = 0.78 + rand() * 0.2;
        attachment = 0.78 + rand() * 0.2;
        shyness = 0.12 + rand() * 0.14;
        outInput[30] = 0.65 + rand() * 0.35;
        outInput[41] = 0.45 + rand() * 0.5;
        valence = 0.8;
        arousal = 0.44;
        social = 0.9;
        expertIdx = 6;
        action = 'approach_camera';
        emotion = rand() < 0.5 ? 'affectionate' : 'vulnerable_teary';
        value = 0.84;
        break;
      case 14: // Proud / confident doodle & achievement -> draw_spontaneous_doodle + E7 Proud
        trust = 0.72 + rand() * 0.22;
        playfulness = 0.72 + rand() * 0.2;
        energy = 0.76 + rand() * 0.2;
        mischief = 0.58 + rand() * 0.24;
        valence = 0.78;
        arousal = 0.64;
        social = 0.54;
        expertIdx = 7;
        action = rand() < 0.55 ? 'draw_spontaneous_doodle' : 'walk_easel';
        emotion = 'proud';
        value = 0.74;
        break;
      case 15: // Deep observant curiosity -> walk_easel / interact_books + E8 Curious
        curiosity = 0.84 + rand() * 0.15;
        energy = 0.66 + rand() * 0.22;
        valence = 0.24;
        arousal = 0.58;
        social = 0.25;
        expertIdx = 8;
        action = rand() < 0.5 ? 'interact_books' : 'interact_sprout';
        emotion = rand() < 0.65 ? 'curious' : 'skeptical';
        value = 0.5;
        break;
      case 16: // Low patience / stubborn grudge -> step_back_shy / emote_pout + E9 Stubborn
        patience = 0.12 + rand() * 0.22;
        shyness = 0.52 + rand() * 0.28;
        trust = 0.22 + rand() * 0.2;
        valence = -0.58;
        arousal = 0.54;
        social = -0.78;
        mischief = 0.42;
        expertIdx = 9;
        action = 'emote_pout';
        emotion = rand() < 0.5 ? 'sulky' : 'tsundere';
        value = -0.62;
        break;
      case 17: // Starstruck wonder at sky/puddle -> interact_sun / interact_puddle + E10 Awe
        curiosity = 0.86 + rand() * 0.13;
        valence = 0.74;
        arousal = 0.8;
        social = 0.6;
        expertIdx = 10;
        action = rand() < 0.5 ? 'interact_sun' : 'interact_puddle';
        emotion = 'starry_eyed';
        value = 0.76;
        break;
      case 18: // Serene, grounded, relieved calm -> sit_bench / interact_tree + E11 Serene
        patience = 0.85 + rand() * 0.14;
        trust = 0.68 + rand() * 0.22;
        overstim = 0.04 + rand() * 0.08;
        loneliness = 0.12 + rand() * 0.16;
        energy = 0.52 + rand() * 0.22;
        valence = 0.44;
        arousal = 0.2;
        social = 0.5;
        expertIdx = 11;
        action = rand() < 0.5 ? 'sit_bench' : 'interact_tree';
        emotion = rand() < 0.55 ? 'serene' : 'relieved';
        value = 0.64;
        break;
      default: // Nostalgic twilight stillness -> interact_mailbox / walk_floor + E11/E4
        hour = 17.5 + rand() * 2.5;
        ambientLight = 0.42 + rand() * 0.25;
        loneliness = 0.45 + rand() * 0.22;
        trust = 0.6 + rand() * 0.25;
        valence = -0.05;
        arousal = 0.24;
        social = 0.35;
        expertIdx = rand() < 0.5 ? 11 : 2;
        action = 'interact_mailbox';
        emotion = 'nostalgic';
        value = 0.34;
        break;
    }

    const rad = (hour / 24) * Math.PI * 2;
    outInput[46] = Math.sin(rad);
    outInput[47] = Math.cos(rad);
    outInput[48] = ambientLight;
    outInput[49] = weather === 0 ? 1 : 0;
    outInput[50] = weather === 1 ? 1 : 0;
    outInput[51] = weather === 2 ? 1 : 0;
    outInput[52] = lampOn;
    outInput[53] = 0.5;
    outInput[54] = wearHat;
    outInput[58] = isDrawing;

    outInput[62] = energy;
    outInput[63] = curiosity;
    outInput[64] = loneliness;
    outInput[65] = trust;
    outInput[66] = shyness;
    outInput[67] = playfulness;
    outInput[68] = patience;
    outInput[69] = attachment;
    outInput[70] = overstim;

    outInput[71] = valence;
    outInput[72] = arousal;
    outInput[73] = social;
    outInput[74] = mischief;

    // Build target rig & expression from expert prototype + OU organic modulation
    const rig = [...EXPERT_RIG_PROTOTYPES[expertIdx]];
    const expr = [...EXPERT_EXPR_PROTOTYPES[expertIdx]];
    // Let OU noise organically drive micro-tilts, eye-darts, and hand asymmetry especially in Quirky/Playful
    const ouScale = expertIdx === 5 ? 0.42 : expertIdx === 0 ? 0.22 : 0.12;
    rig[0] = clamp(rig[0] + outInput[OU_OFFSET + 0] * ouScale, -0.95, 0.95);
    rig[2] = clamp(rig[2] + outInput[OU_OFFSET + 1] * ouScale, -0.95, 0.95);
    rig[3] = clamp(rig[3] + outInput[OU_OFFSET + 2] * ouScale * 1.1, -0.95, 0.95);
    rig[4] = clamp(rig[4] + outInput[OU_OFFSET + 3] * ouScale, -0.95, 0.95);
    rig[14] = clamp(rig[14] + outInput[OU_OFFSET + 4] * ouScale * 1.1, -0.95, 0.95);

    return {
      expertIdx,
      actionIdx: EMBODIED_ACTIONS.indexOf(action),
      emotionIdx: MI_EMOTIONS.indexOf(emotion),
      value,
      rig,
      expr,
    };
  }

  public runNewbornBootstrap(totalSteps = 4400, seed = 98765): void {
    const rand = mulberry32(seed);
    const input = new Float32Array(SENSORY_DIM);
    const usage = new Float32Array(EXPERT_COUNT).fill(1 / EXPERT_COUNT);
    this.gruHidden.fill(0);

    for (let step = 0; step < totalSteps; step++) {
      const progress = step / totalSteps;
      const lr = 0.068 * (1 - 0.55 * progress);
      const s = this.sampleBootstrapScenario(rand, input);
      this.trainBootstrapSample(
        input,
        s.expertIdx,
        s.actionIdx,
        s.emotionIdx,
        s.value,
        s.rig,
        s.expr,
        lr,
        usage,
      );
    }

    this.gruHidden.fill(0);
    this.anchorWeights.set(this.weights);
    this.bootstrapped = true;
  }

  public async runNewbornBootstrapChunked(
    totalSteps = 4400,
    chunkSize = 400,
    seed = 98765,
  ): Promise<void> {
    const rand = mulberry32(seed);
    const input = new Float32Array(SENSORY_DIM);
    const usage = new Float32Array(EXPERT_COUNT).fill(1 / EXPERT_COUNT);
    this.gruHidden.fill(0);

    let step = 0;
    while (step < totalSteps) {
      const end = Math.min(totalSteps, step + chunkSize);
      for (; step < end; step++) {
        const progress = step / totalSteps;
        const lr = 0.068 * (1 - 0.55 * progress);
        const s = this.sampleBootstrapScenario(rand, input);
        this.trainBootstrapSample(
          input,
          s.expertIdx,
          s.actionIdx,
          s.emotionIdx,
          s.value,
          s.rig,
          s.expr,
          lr,
          usage,
        );
      }
      await new Promise((r) => setTimeout(r, 0));
    }

    this.gruHidden.fill(0);
    this.anchorWeights.set(this.weights);
    this.bootstrapped = true;
  }

  public resetToNewborn(seed = Date.now() & 0xfffffff): void {
    this.initXavierWeights(seed);
    this.gruHidden.fill(0);
    this.ouNoise.fill(0);
    this.actionCooldowns.fill(0);
    this.eligibilityTraces = [];
    this.undoStack = [];
    this.frozenLayers.clear();
    this.drives = createDefaultDrives();
    this.affective4D = createDefaultAffective4D();
    this.actionPreferences = createDefaultActionPreferences();
    this.moeConfig = createDefaultMoEConfig();
    this.totalLearningUpdates = 0;
    this.totalStepsLived = 0;
    this.lastSeenTimestamp = Date.now();
    this.runNewbornBootstrap(4400, seed);
  }

  // ============================================================================
  // Adjustable Neural Weights Lab API (Named Synapses + Raw Matrix + Undo + Freeze)
  // ============================================================================
  private pushUndoSnapshot(): void {
    this.undoStack.push(new Float32Array(this.weights));
    if (this.undoStack.length > 5) {
      this.undoStack.shift();
    }
  }

  public getUndoDepth(): number {
    return this.undoStack.length;
  }

  public undoLastWeightEdit(): boolean {
    const prev = this.undoStack.pop();
    if (!prev) return false;
    this.weights.set(prev);
    return true;
  }

  public toggleLayerFrozen(layerId: string): boolean {
    if (this.frozenLayers.has(layerId)) {
      this.frozenLayers.delete(layerId);
      return false;
    }
    this.frozenLayers.add(layerId);
    return true;
  }

  public isLayerFrozen(layerId: string): boolean {
    return this.frozenLayers.has(layerId);
  }

  public getNamedSynapseWeight(sourceIdx: number, targetKey: string): number {
    const target = NAMED_SYNAPSE_TARGETS.find((t) => t.key === targetKey);
    if (!target || sourceIdx < 0 || sourceIdx >= SENSORY_DIM) return 0;
    const layer = NEURAL_LAYER_MAP[target.layerId];
    return this.weights[layer.offset + target.row * layer.cols + sourceIdx];
  }

  public setNamedSynapseWeight(
    sourceIdx: number,
    targetKey: string,
    value: number,
    recordUndo = true,
  ): void {
    const target = NAMED_SYNAPSE_TARGETS.find((t) => t.key === targetKey);
    if (!target || sourceIdx < 0 || sourceIdx >= SENSORY_DIM) return;
    if (recordUndo) this.pushUndoSnapshot();
    const layer = NEURAL_LAYER_MAP[target.layerId];
    this.weights[layer.offset + target.row * layer.cols + sourceIdx] = clamp(value, -5.0, 5.0);
  }

  public resetNamedSynapseWeight(sourceIdx: number, targetKey: string): number {
    const target = NAMED_SYNAPSE_TARGETS.find((t) => t.key === targetKey);
    if (!target || sourceIdx < 0 || sourceIdx >= SENSORY_DIM) return 0;
    this.pushUndoSnapshot();
    const layer = NEURAL_LAYER_MAP[target.layerId];
    const idx = layer.offset + target.row * layer.cols + sourceIdx;
    this.weights[idx] = this.anchorWeights[idx];
    return this.weights[idx];
  }

  public getLayerSlice(layerId: string): Float32Array | null {
    const layer = NEURAL_LAYER_MAP[layerId];
    if (!layer) return null;
    return this.weights.subarray(layer.offset, layer.offset + layer.rows * layer.cols);
  }

  public getLayerStats(layerId: string): LayerStats | null {
    const slice = this.getLayerSlice(layerId);
    if (!slice || slice.length === 0) return null;
    let min = Infinity;
    let max = -Infinity;
    let sum = 0;
    let active = 0;
    for (let i = 0; i < slice.length; i++) {
      const v = slice[i];
      if (v < min) min = v;
      if (v > max) max = v;
      sum += v;
      if (Math.abs(v) > 0.02) active++;
    }
    const mean = sum / slice.length;
    let varSum = 0;
    for (let i = 0; i < slice.length; i++) {
      const d = slice[i] - mean;
      varSum += d * d;
    }
    return {
      min,
      max,
      mean,
      std: Math.sqrt(varSum / slice.length),
      activePct: (active / slice.length) * 100,
      count: slice.length,
      frozen: this.frozenLayers.has(layerId),
    };
  }

  public getLayerWeight(layerId: string, row: number, col: number): number {
    const layer = NEURAL_LAYER_MAP[layerId];
    if (!layer) return 0;
    const r = clamp(Math.floor(row), 0, layer.rows - 1);
    const c = clamp(Math.floor(col), 0, layer.cols - 1);
    return this.weights[layer.offset + r * layer.cols + c];
  }

  public setLayerWeight(
    layerId: string,
    row: number,
    col: number,
    value: number,
    recordUndo = true,
  ): void {
    const layer = NEURAL_LAYER_MAP[layerId];
    if (!layer) return;
    const r = clamp(Math.floor(row), 0, layer.rows - 1);
    const c = clamp(Math.floor(col), 0, layer.cols - 1);
    if (recordUndo) this.pushUndoSnapshot();
    this.weights[layer.offset + r * layer.cols + c] = clamp(value, -5.0, 5.0);
  }

  public injectLayerNoise(layerId: string, sigma: number): void {
    const layer = NEURAL_LAYER_MAP[layerId];
    if (!layer) return;
    this.pushUndoSnapshot();
    const s = clamp(sigma, 0.001, 1.5);
    const len = layer.rows * layer.cols;
    for (let i = 0; i < len; i++) {
      const idx = layer.offset + i;
      this.weights[idx] = clamp(this.weights[idx] + boxMuller(this.ouRand) * s, -5.0, 5.0);
    }
  }

  public scaleLayerWeights(layerId: string, factor: number): void {
    const layer = NEURAL_LAYER_MAP[layerId];
    if (!layer) return;
    this.pushUndoSnapshot();
    const len = layer.rows * layer.cols;
    for (let i = 0; i < len; i++) {
      const idx = layer.offset + i;
      this.weights[idx] = clamp(this.weights[idx] * factor, -5.0, 5.0);
    }
  }

  public pruneSmallLayerWeights(layerId: string, fraction: number): void {
    const layer = NEURAL_LAYER_MAP[layerId];
    if (!layer) return;
    const f = clamp(fraction, 0.01, 0.95);
    this.pushUndoSnapshot();
    const len = layer.rows * layer.cols;
    const mags = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      mags[i] = Math.abs(this.weights[layer.offset + i]);
    }
    mags.sort();
    const threshold = mags[Math.min(len - 1, Math.floor(len * f))];
    for (let i = 0; i < len; i++) {
      const idx = layer.offset + i;
      if (Math.abs(this.weights[idx]) <= threshold) {
        this.weights[idx] = 0;
      }
    }
  }

  public getTopActions(
    probs: Float32Array,
    count = 3,
  ): Array<{ id: EmbodiedActionId; label: string; prob: number }> {
    const items = EMBODIED_ACTIONS.map((id, i) => ({
      id,
      label: ACTION_LABELS[id],
      prob: probs[i] ?? 0,
    }));
    items.sort((a, b) => b.prob - a.prob);
    return items.slice(0, count);
  }

  public getLearnedHabitsSummary(wearHat = false): string[] {
    const habits: string[] = [];
    const entries = Object.entries(this.actionPreferences) as [EmbodiedActionId, number][];
    entries.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
    for (const [act, score] of entries) {
      if (!wearHat && act === 'toggle_beret') continue;
      if (score >= 0.3) {
        habits.push(`loves to ${ACTION_LABELS[act]}`);
      } else if (score <= -0.3) {
        habits.push(`hesitates to ${ACTION_LABELS[act]}`);
      }
      if (habits.length >= 4) break;
    }
    if (this.drives.trust >= 0.72) habits.push('leans close warmly when you zoom in');
    else if (this.drives.shyness >= 0.7) habits.push('peeks shyly and tucks hands when close');
    if (this.drives.loneliness >= 0.65) habits.push('drifts toward your side of the paper');
    if (habits.length === 0) {
      habits.push('still forming habits from your touches and quiet company');
    }
    return habits.slice(0, 4);
  }

  public serializeMind(): SerializedMiMind {
    return {
      version: 4,
      paramCount: this.paramCount,
      bootstrapped: this.bootstrapped,
      totalLearningUpdates: this.totalLearningUpdates,
      totalStepsLived: this.totalStepsLived,
      lastSeenTimestamp: Date.now(),
      drives: { ...this.drives },
      affective4D: { ...this.affective4D },
      actionPreferences: { ...this.actionPreferences },
      moeConfig: {
        ...this.moeConfig,
        manualExpertWeights: [...this.moeConfig.manualExpertWeights],
        mutedExperts: [...this.moeConfig.mutedExperts],
      },
      frozenLayers: Array.from(this.frozenLayers),
      weightsB64: float32ToBase64(this.weights),
      anchorWeightsB64: float32ToBase64(this.anchorWeights),
      gruHidden: Array.from(this.gruHidden),
    };
  }

  public deserializeMind(raw: unknown): boolean {
    if (!raw || typeof raw !== 'object') return false;
    const obj = raw as Partial<SerializedMiMind>;
    if (obj.version !== 4 || obj.paramCount !== TOTAL_PARAMS) return false;
    if (typeof obj.weightsB64 !== 'string' || typeof obj.anchorWeightsB64 !== 'string') {
      return false;
    }

    const loadedW = base64ToFloat32(obj.weightsB64, TOTAL_PARAMS);
    const loadedAnchor = base64ToFloat32(obj.anchorWeightsB64, TOTAL_PARAMS);
    if (!loadedW || !loadedAnchor) return false;

    this.weights.set(loadedW);
    this.anchorWeights.set(loadedAnchor);

    if (Array.isArray(obj.gruHidden) && obj.gruHidden.length === GRU_DIM) {
      for (let i = 0; i < GRU_DIM; i++) {
        const v = Number(obj.gruHidden[i]);
        this.gruHidden[i] = Number.isFinite(v) ? clamp(v, -2, 2) : 0;
      }
    }

    if (obj.drives && typeof obj.drives === 'object') {
      const def = createDefaultDrives();
      const d = obj.drives as Partial<InternalDrives>;
      this.drives = {
        energy: clamp(Number(d.energy ?? def.energy), 0.04, 0.99),
        curiosity: clamp(Number(d.curiosity ?? def.curiosity), 0.04, 0.99),
        loneliness: clamp(Number(d.loneliness ?? def.loneliness), 0.02, 0.99),
        trust: clamp(Number(d.trust ?? def.trust), 0.04, 0.99),
        shyness: clamp(Number(d.shyness ?? def.shyness), 0.04, 0.99),
        playfulness: clamp(Number(d.playfulness ?? def.playfulness), 0.04, 0.99),
        patience: clamp(Number(d.patience ?? def.patience), 0.04, 0.99),
        attachment: clamp(Number(d.attachment ?? def.attachment), 0.04, 0.99),
        overstimulation: clamp(Number(d.overstimulation ?? def.overstimulation), 0.02, 0.99),
      };
    }

    if (obj.affective4D && typeof obj.affective4D === 'object') {
      const a = obj.affective4D as Partial<AffectiveCore4D>;
      this.affective4D = {
        valence: clamp(Number(a.valence ?? 0.08), -1, 1),
        arousal: clamp(Number(a.arousal ?? 0.44), 0.02, 1),
        socialOpenness: clamp(Number(a.socialOpenness ?? 0.05), -1, 1),
        mischief: clamp(Number(a.mischief ?? 0.24), 0, 1),
      };
    }

    if (obj.actionPreferences && typeof obj.actionPreferences === 'object') {
      const nextPrefs = createDefaultActionPreferences();
      for (const id of EMBODIED_ACTIONS) {
        const val = Number((obj.actionPreferences as Record<string, unknown>)[id]);
        if (Number.isFinite(val)) nextPrefs[id] = clamp(val, -3, 3);
      }
      this.actionPreferences = nextPrefs;
    }

    if (obj.moeConfig && typeof obj.moeConfig === 'object') {
      const def = createDefaultMoEConfig();
      const mc = obj.moeConfig as Partial<MoEControlConfig>;
      this.moeConfig = {
        gateMode: mc.gateMode === 'manual' ? 'manual' : 'auto',
        manualExpertWeights:
          Array.isArray(mc.manualExpertWeights) && mc.manualExpertWeights.length === EXPERT_COUNT
            ? mc.manualExpertWeights.map((n) => clamp(Number(n) || 0, 0, 1))
            : def.manualExpertWeights,
        soloExpert:
          typeof mc.soloExpert === 'number' && mc.soloExpert >= 0 && mc.soloExpert < EXPERT_COUNT
            ? mc.soloExpert
            : null,
        mutedExperts:
          Array.isArray(mc.mutedExperts) && mc.mutedExperts.length === EXPERT_COUNT
            ? mc.mutedExperts.map(Boolean)
            : def.mutedExperts,
        ouAmplitude: clamp(Number(mc.ouAmplitude ?? def.ouAmplitude), 0, 1.8),
        ouDriftSpeed: clamp(Number(mc.ouDriftSpeed ?? def.ouDriftSpeed), 0.2, 2.5),
        gateTemperature: clamp(Number(mc.gateTemperature ?? def.gateTemperature), 0.25, 2.5),
        gateSmoothing: clamp(Number(mc.gateSmoothing ?? def.gateSmoothing), 0.05, 0.96),
        bodyExpressionScale: clamp(Number(mc.bodyExpressionScale ?? def.bodyExpressionScale), 0, 2.0),
        facialExpressionScale: clamp(Number(mc.facialExpressionScale ?? def.facialExpressionScale), 0, 2.0),
      };
    }

    this.frozenLayers.clear();
    if (Array.isArray(obj.frozenLayers)) {
      for (const lid of obj.frozenLayers) {
        if (typeof lid === 'string' && NEURAL_LAYER_MAP[lid]) {
          this.frozenLayers.add(lid);
        }
      }
    }

    this.bootstrapped = Boolean(obj.bootstrapped);
    this.totalLearningUpdates = Math.max(0, Math.floor(Number(obj.totalLearningUpdates) || 0));
    this.totalStepsLived = Math.max(0, Math.floor(Number(obj.totalStepsLived) || 0));
    const lastSeen = Number(obj.lastSeenTimestamp);
    if (Number.isFinite(lastSeen) && lastSeen > 0) {
      this.timeAwayOnReturnSec = Math.max(0, (Date.now() - lastSeen) / 1000);
      this.lastSeenTimestamp = Date.now();
    }
    return true;
  }
}

export {
  MiMotorMicroMoE,
  MiSemanticEarsMoE,
  MiWorldCognitiveMoE,
  MiEpisodicMemoryNet,
  MOTOR_MICRO_IN_DIM,
  MOTOR_MICRO_H_DIM,
  MOTOR_MICRO_EXP_H,
  MOTOR_MICRO_EXPERTS,
  SEMANTIC_CTX_DIM,
  SEMANTIC_IN_DIM,
  SEMANTIC_H_DIM,
  SEMANTIC_EXP_H,
  SEMANTIC_EXPERTS,
  SEMANTIC_TONE_DIM,
  SEMANTIC_CONCEPT_DIM,
  SEMANTIC_MEMKEY_DIM,
  WORLD_COG_IN_DIM,
  WORLD_COG_H_DIM,
  WORLD_COG_EXP_H,
  WORLD_COG_EXPERTS,
  WORLD_STATE_DIM,
  WORLD_DRIVES_DIM,
  EPISODIC_IN_DIM,
  EPISODIC_H_DIM,
  EPISODIC_OUT_DIM,
  EPISODIC_PREF_DIM,
  EPISODIC_GATE_DIM,
  type MotorMicroForwardResult,
  type SemanticEarsForwardResult,
  type WorldCognitiveForwardResult,
  type EpisodicMemoryForwardResult,
} from './miDenseBrain';


