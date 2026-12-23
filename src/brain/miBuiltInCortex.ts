/**
 * Mi's Deeper Built-In Neural Cortex (`miBuiltInCortex.ts`)
 * ---------------------------------------------------------
 * Pure-TypeScript, deterministic-seeded (`~53K` Float32Array parameters, `< 220 KB` RAM)
 * neural cortex that runs with ZERO external model downloads AND continuously drives
 * Mi's subconscious emotions, associative memory, and autonomous policy alongside Slot 1/2.
 *
 * Architecture (zero per-frame heap allocations, sub-2ms forward pass):
 *  1. Multi-Scale 128-dim Semantic & Affective Encoder:
 *     - Word unigrams + bigrams + character trigrams (signed FNV-1a hashed projections)
 *     - Punctuation, cadence, emphasis (?, !, ..., caps ratio, length)
 *     - 14 curated semantic prototype anchor clusters (greeting, farewell, affection,
 *       teasing, sadness/comfort, curiosity/questions, world objects, drawing/art,
 *       weather/sky, games, memory/name, compliments, apologies, feelings/status)
 *     - Optional live fusion with Slot 2 768-dim neural embeddings when available
 *  2. 64-dim Recurrent Temporal Working-State GRU Cell (h_t):
 *     - True GRU gates (z_t, r_t, h~_t, h_t) with live `gruMomentum` modulation
 *     - Preserves emotional inertia across turns, caresses, pokes, drawings & surprises
 *  3. 2-Layer Residual Cortex MLP:
 *     - Input 96 [32 semantic+drive projection + 64 GRU state]
 *       -> Hidden 128 [LayerNorm + GELU]
 *       -> Hidden 96 [Residual + LayerNorm + GELU]
 *       -> 5 Multi-Head Outputs:
 *          * 6-Trait MoE Personality Logits (Playful, Shy, Lonely, Mischievous, Dreamy, Quirky)
 *          * Continuous Mood Trajectory (deltaValence, deltaArousal)
 *          * 24 Rig Expression Distribution (1-to-1 with MiEmotionName)
 *          * 8 Autonomous Action Policy Scores
 *          * 16 Intent & Dialogue Strategy Scores
 *  4. Continuous Modern Hopfield Associative Memory (128-dim Softmax Attention):
 *     - Up to 256 episodic keys in flat Float32Array(256 * 128)
 *     - Temperature-scaled softmax(beta * K * q) in < 0.5ms
 *  5. Safe Online Hebbian / Reward-Modulated Plasticity:
 *     - Bounded residual adapter deltaW strictly clamped in [-0.35, +0.35]
 *     - Weight decay 0.995 per update, debounced localStorage persistence, instant reset
 */

import { useSyncExternalStore } from 'react';
import { miConfigRef } from '../config/miTuneConfig';
import type { MiEmotionName } from '../components/MiCharacterModel';
import { miBrainWorker } from './miBrainWorker';

export const BUILTIN_EMBED_DIM = 128;
export const BUILTIN_SEM_PROJ_DIM = 32;
export const BUILTIN_DRIVE_DIM = 8;
export const BUILTIN_GRU_IN_DIM = 24; // 16 semantic + 8 live drives
export const BUILTIN_GRU_DIM = 64;
export const BUILTIN_MLP_IN_DIM = 96; // 32 semantic/drive + 64 GRU
export const BUILTIN_MLP_H1_DIM = 128;
export const BUILTIN_MLP_H2_DIM = 96;
export const BUILTIN_HOPFIELD_CAP = 256;
export const BUILTIN_PLASTICITY_POOL_DIM = 16;
export const BUILTIN_PLASTICITY_CLAMP = 0.35;
export const BUILTIN_PLASTICITY_DECAY = 0.995;

export const CORTEX_MOE_TRAITS = [
  'playful',
  'shy',
  'lonely',
  'mischievous',
  'dreamy',
  'quirky',
] as const;
export type CortexMoeTrait = (typeof CORTEX_MOE_TRAITS)[number];

export const CORTEX_RIG_EMOTIONS: readonly MiEmotionName[] = [
  'neutral',
  'happy',
  'joyful_giddy',
  'tender',
  'cozy',
  'curious',
  'awe_struck',
  'mischievous',
  'smug',
  'shy',
  'bashful_flustered',
  'lonely',
  'wistful',
  'sad',
  'pouty',
  'sulky',
  'startled',
  'surprised',
  'restless',
  'sleepy',
  'sleepy_drowsy',
  'annoyed',
  'confused',
  'focused',
] as const;

export const CORTEX_ACTION_POLICIES = [
  'wander_meadow',
  'inspect_landmark',
  'watch_butterfly',
  'approach_user',
  'inspect_drawing',
  'play_ball',
  'sit_quietly',
  'ambient_whisper',
] as const;
export type CortexActionPolicy = (typeof CORTEX_ACTION_POLICIES)[number];

export const CORTEX_DIALOGUE_STRATEGIES = [
  'warm_reciprocate',
  'shy_deflect',
  'playful_tease',
  'curious_followup',
  'gentle_comfort',
  'share_observation',
  'recall_memory',
  'comment_weather',
  'react_drawing',
  'answer_feeling',
  'remember_name',
  'quiet_presence',
  'greeting_soft',
  'farewell_soft',
  'apology_forgive',
  'play_invite',
] as const;
export type CortexDialogueStrategy = (typeof CORTEX_DIALOGUE_STRATEGIES)[number];

const TOTAL_HEAD_OUT =
  CORTEX_MOE_TRAITS.length +
  2 +
  CORTEX_RIG_EMOTIONS.length +
  CORTEX_ACTION_POLICIES.length +
  CORTEX_DIALOGUE_STRATEGIES.length; // 6 + 2 + 24 + 8 + 16 = 56

const HEAD_OFFSET_MOE = 0;
const HEAD_OFFSET_MOOD = 6;
const HEAD_OFFSET_RIG = 8;
const HEAD_OFFSET_ACTION = 32;
const HEAD_OFFSET_STRATEGY = 40;

export interface CortexLiveDrives {
  curiosity: number; // 0..1
  loneliness: number; // 0..1
  energy: number; // 0..1
  affection: number; // 0..1
  surprise: number; // 0..1
  timeOfDayNorm: number; // 0 (dawn) .. 0.33 (day) .. 0.66 (dusk) .. 1 (night)
  weatherNorm: number; // 0 (breeze), 0.5 (petals), 1 (drizzle)
  focusDistanceNorm: number; // 0 (very close) .. 1 (far)
}

export interface HopfieldMemoryMeta {
  id: string;
  topic: string;
  emotionTag: string;
  landmark: string;
  snippet: string;
  rewardValence: number; // -1..+1
  ts: number;
}

export interface HopfieldRetrievalHit {
  meta: HopfieldMemoryMeta;
  attentionWeight: number; // 0..1 softmax probability
  cosineSimilarity: number; // -1..+1 raw cosine
  index: number;
}

export interface CortexForwardOutput {
  moeWeights: Record<CortexMoeTrait, number>;
  deltaValence: number; // -0.35..+0.35
  deltaArousal: number; // -0.35..+0.35
  topRigEmotion: MiEmotionName;
  rigScores: Float32Array; // read-only view of 24-dim softmax
  topActionPolicy: CortexActionPolicy;
  actionScores: Float32Array; // read-only view of 8-dim softmax
  topStrategy: CortexDialogueStrategy;
  strategyScores: Float32Array; // read-only view of 16-dim softmax
  gruNorm: number;
  forwardMs: number;
}

export interface BuiltInCortexSnapshot {
  paramCount: number;
  ramKb: number;
  lastForwardMs: number;
  gruNorm: number;
  hopfieldCount: number;
  hopfieldCapacity: number;
  plasticityUpdates: number;
  plasticityWeightNorm: number;
  topStrategy: CortexDialogueStrategy;
  topAction: CortexActionPolicy;
  topRigEmotion: MiEmotionName;
  moeWeights: Record<CortexMoeTrait, number>;
  moodDelta: { valence: number; arousal: number };
  lastHopfieldHits: Array<{
    id: string;
    topic: string;
    snippet: string;
    emotionTag: string;
    landmark: string;
    attentionPct: number;
    cosinePct: number;
    ts: number;
  }>;
  lastPlasticityReason: string;
  lastEventLabel: string;
  updatedAt: number;
}

const STORAGE_KEY = 'mi_builtin_cortex_state_v1';

// 14 curated semantic prototype anchor clusters occupying dedicated dims [88..115] (2 dims each)
// plus lexical hash space [0..79] and punctuation/cadence features [80..87], and composite cues [116..127].
const SEMANTIC_ANCHORS: ReadonlyArray<{
  id: string;
  dimA: number;
  dimB: number;
  keywords: readonly string[];
  phrases?: readonly string[];
}> = [
  {
    id: 'greeting',
    dimA: 88,
    dimB: 89,
    keywords: ['hi', 'hey', 'hello', 'morning', 'evening', 'yo', 'hiya', 'sup', 'back', 'yumi'],
    phrases: ['good morning', 'good afternoon', 'im back', "i'm back", 'hey mi', 'hi mi', 'hey yumi', 'hi yumi'],
  },
  {
    id: 'farewell',
    dimA: 90,
    dimB: 91,
    keywords: ['bye', 'goodbye', 'goodnight', 'night', 'later', 'leaving', 'cya', 'sleep', 'gtg'],
    phrases: ['see you', 'good night', 'gotta go', 'talk later', 'sweet dreams'],
  },
  {
    id: 'affection',
    dimA: 92,
    dimB: 93,
    keywords: ['love', 'hug', 'pet', 'pat', 'caress', 'warm', 'sweet', 'dear', 'hold', 'cuddle', 'miss', 'heart', 'fond'],
    phrases: ['miss you', 'love you', 'missed you', 'stay close', 'good girl'],
  },
  {
    id: 'teasing',
    dimA: 94,
    dimB: 95,
    keywords: ['poke', 'boop', 'bonk', 'silly', 'goofy', 'smug', 'tease', 'gremlin', 'short', 'tiny', 'weirdo', 'cheeky', 'haha', 'hehe', 'lol', 'cheat', 'cheater', 'dizzy'],
    phrases: ['gotcha', 'too slow', 'funny hat', 'caught you', 'under the cup'],
  },
  {
    id: 'sadness_comfort',
    dimA: 96,
    dimB: 97,
    keywords: ['sad', 'lonely', 'tired', 'exhausted', 'cry', 'crying', 'hurt', 'rough', 'hard', 'anxious', 'stressed', 'down', 'empty', 'alone', 'heavy', 'scared', 'worried', 'void', 'nothing'],
    phrases: ['bad day', 'rough day', 'long day', 'feel awful', 'not okay', 'miss home', 'nothing here', 'white void'],
  },
  {
    id: 'curiosity_question',
    dimA: 98,
    dimB: 99,
    keywords: ['what', 'why', 'how', 'where', 'who', 'wonder', 'curious', 'think', 'know', 'explain', 'tell', 'looking', 'doing', 'see'],
    phrases: ['what are you', 'what do you', 'how do you', 'tell me', 'looking at', 'do you see'],
  },
  {
    id: 'world_objects',
    dimA: 100,
    dimB: 101,
    keywords: ['lamp', 'lantern', 'tree', 'pine', 'bench', 'gazebo', 'carousel', 'music', 'butterfly', 'butterflies', 'puddle', 'sprout', 'flower', 'crayon', 'books', 'mailbox', 'letter', 'postcard', 'ball', 'block', 'blocks', 'mirror', 'reflection', 'copying', 'tea', 'hat', 'ribbon', 'fence', 'grass', 'clearing', 'meadow', 'disc'],
    phrases: ['music box', 'paper tree', 'blue butterfly', 'over there', 'pine tree', 'in the mirror', 'crayon flower'],
  },
  {
    id: 'drawing_art',
    dimA: 102,
    dimB: 103,
    keywords: ['draw', 'drawing', 'sketch', 'paint', 'brush', 'easel', 'canvas', 'doodle', 'crayon', 'chalk', 'color', 'picture', 'art', 'chalkboard'],
    phrases: ['i drew', 'look at my', 'my drawing', 'draw something', 'floor drawing'],
  },
  {
    id: 'weather_sky',
    dimA: 104,
    dimB: 105,
    keywords: ['rain', 'drizzle', 'breeze', 'wind', 'petals', 'sky', 'sun', 'moon', 'stars', 'dusk', 'dawn', 'sunset', 'cloud', 'clouds', 'weather', 'warm', 'chilly', 'snow', 'snowing', 'winter', 'cold', 'footprint', 'footprints'],
    phrases: ['the sky', 'the rain', 'at night', 'night sky', 'snowing again', 'in the snow'],
  },
  {
    id: 'games_play',
    dimA: 106,
    dimB: 107,
    keywords: ['play', 'game', 'catch', 'kick', 'toss', 'guess', 'hangman', 'tictactoe', 'hide', 'seek', 'chase', 'fun', 'bored', 'toy', 'cup', 'cups', 'shell', 'shuffle', 'count', 'counting'],
    phrases: ['tic tac toe', 'hide and seek', 'play a game', 'kick the ball', 'play with me', 'shell game', 'three cups'],
  },
  {
    id: 'memory_name',
    dimA: 108,
    dimB: 109,
    keywords: ['remember', 'memory', 'recall', 'forgot', 'forget', 'name', 'called', 'before', 'earlier', 'yesterday', 'promised', 'diary'],
    phrases: ['my name is', 'call me', 'whats my name', "what's my name", 'do you remember', 'remember when', 'know my name'],
  },
  {
    id: 'compliment',
    dimA: 110,
    dimB: 111,
    keywords: ['cute', 'pretty', 'adorable', 'smart', 'clever', 'lovely', 'nice', 'good', 'best', 'beautiful', 'wonderful', 'awesome', 'proud', 'gentle', 'kind'],
    phrases: ['you look', 'so cute', 'very cute', 'really smart', 'good job', 'like your'],
  },
  {
    id: 'apology',
    dimA: 112,
    dimB: 113,
    keywords: ['sorry', 'apologize', 'forgive', 'oops', 'accident', 'mybad', 'pardon', 'regret'],
    phrases: ['my bad', 'i am sorry', "i'm sorry", 'didnt mean', "didn't mean", 'forgive me'],
  },
  {
    id: 'feelings_status',
    dimA: 114,
    dimB: 115,
    keywords: ['feel', 'feeling', 'mood', 'okay', 'alright', 'happy', 'angry', 'mad', 'sulky', 'pouty', 'sleepy', 'bored', 'cozy', 'shy', 'nervous'],
    phrases: ['how are you', 'how do you feel', 'are you okay', 'are you mad', 'are you sad', 'are you sleepy'],
  },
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

function fnv1a32(str: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h;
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
  // Fast tanh approximation of GELU
  const c = 0.7978845608028654 * (x + 0.044715 * x * x * x);
  return 0.5 * x * (1 + Math.tanh(c));
}

function layerNormInPlace(
  vec: Float32Array,
  gamma: Float32Array,
  beta: Float32Array,
  len: number,
): void {
  let mean = 0;
  for (let i = 0; i < len; i++) mean += vec[i];
  mean /= len;
  let variance = 0;
  for (let i = 0; i < len; i++) {
    const d = vec[i] - mean;
    variance += d * d;
  }
  const invStd = 1 / Math.sqrt(variance / len + 1e-5);
  for (let i = 0; i < len; i++) {
    vec[i] = (vec[i] - mean) * invStd * gamma[i] + beta[i];
  }
}

function softmaxSlice(
  logits: Float32Array,
  offset: number,
  len: number,
  out: Float32Array,
  temperature = 1,
): number {
  let maxVal = -Infinity;
  const invT = 1 / Math.max(0.05, temperature);
  for (let i = 0; i < len; i++) {
    const v = logits[offset + i] * invT;
    if (v > maxVal) maxVal = v;
  }
  let sum = 0;
  for (let i = 0; i < len; i++) {
    const e = Math.exp(clamp(logits[offset + i] * invT - maxVal, -30, 30));
    out[i] = e;
    sum += e;
  }
  const invSum = sum > 1e-12 ? 1 / sum : 1 / len;
  let bestIdx = 0;
  let bestVal = -1;
  for (let i = 0; i < len; i++) {
    out[i] *= invSum;
    if (out[i] > bestVal) {
      bestVal = out[i];
      bestIdx = i;
    }
  }
  return bestIdx;
}

/**
 * Multi-Scale 128-dim Built-In Semantic & Affective Encoder.
 * Writes directly into `out` (length 128) with zero output allocation.
 */
export function encodeBuiltInText128(text: string, out: Float32Array): Float32Array {
  out.fill(0);
  const raw = text || '';
  const trimmed = raw.trim();
  if (!trimmed) {
    out[0] = 1;
    return out;
  }

  const lower = trimmed.toLowerCase();
  const clean = lower.replace(/[^a-z0-9'\s?!.]/g, ' ').replace(/\s+/g, ' ').trim();
  const tokens = clean
    .replace(/[?!.]+/g, ' ')
    .trim()
    .split(/\s+/)
    .filter(Boolean);

  // 1. Word unigrams -> hashed signed projection across dims [0..79]
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const h1 = fnv1a32(`u:${tok}`);
    const h2 = fnv1a32(`u2:${tok}`);
    const idx1 = h1 % 80;
    const idx2 = h2 % 80;
    const sign1 = (h1 & 0x100) !== 0 ? 1 : -1;
    const sign2 = (h2 & 0x200) !== 0 ? 1 : -1;
    const w = tok.length >= 4 ? 1.15 : 0.78;
    out[idx1] += sign1 * w;
    out[idx2] += sign2 * (w * 0.65);

    // 2. Character trigrams for typo/morphology resilience -> dims [0..79]
    const padded = `^${tok}$`;
    for (let c = 0; c <= padded.length - 3; c++) {
      const tri = padded.slice(c, c + 3);
      const ht = fnv1a32(`t:${tri}`);
      const tIdx = ht % 80;
      const tSign = (ht & 0x80) !== 0 ? 1 : -1;
      out[tIdx] += tSign * 0.28;
    }
  }

  // 3. Word bigrams -> dims [0..79]
  for (let i = 0; i < tokens.length - 1; i++) {
    const bg = `${tokens[i]}_${tokens[i + 1]}`;
    const hb = fnv1a32(`b:${bg}`);
    const bIdx = hb % 80;
    const bSign = (hb & 0x400) !== 0 ? 1 : -1;
    out[bIdx] += bSign * 0.92;
  }

  // 4. Punctuation, cadence, emphasis & length features -> dims [80..87]
  let qCount = 0;
  let exCount = 0;
  let upperCount = 0;
  let alphaCount = 0;
  for (let i = 0; i < trimmed.length; i++) {
    const ch = trimmed[i];
    if (ch === '?') qCount++;
    else if (ch === '!') exCount++;
    if (ch >= 'A' && ch <= 'Z') {
      upperCount++;
      alphaCount++;
    } else if (ch >= 'a' && ch <= 'z') {
      alphaCount++;
    }
  }
  const hasEllipsis = trimmed.includes('...') || trimmed.includes('…');
  const capsRatio = alphaCount > 2 ? upperCount / alphaCount : 0;
  const normLen = clamp(tokens.length / 16, 0, 1);

  out[80] = clamp(qCount * 1.15, 0, 2.2); // questioning cadence
  out[81] = clamp(exCount * 0.95, 0, 2.2); // excitement/emphasis
  out[82] = hasEllipsis ? 1.35 : 0; // trailing/hesitant/poetic cadence
  out[83] = capsRatio > 0.45 ? 1.25 : capsRatio * 1.1; // shouting / high emphasis
  out[84] = normLen * 1.2; // utterance length
  out[85] = tokens.length <= 2 ? 1.1 : 0; // crisp short utterance
  out[86] = /\b(you|your|mi|yumi)\b/.test(lower) ? 0.95 : 0; // directed at Mi
  out[87] = /\b(i|me|my|im|i'm)\b/.test(lower) ? 0.95 : 0; // user self-disclosure

  // 5. 14 curated semantic prototype anchor clusters -> dims [88..115]
  const tokenSet = new Set(tokens);
  for (let a = 0; a < SEMANTIC_ANCHORS.length; a++) {
    const anchor = SEMANTIC_ANCHORS[a];
    let hitScore = 0;
    for (let k = 0; k < anchor.keywords.length; k++) {
      if (tokenSet.has(anchor.keywords[k])) {
        hitScore += 1.35;
      }
    }
    if (anchor.phrases) {
      for (let p = 0; p < anchor.phrases.length; p++) {
        if (lower.includes(anchor.phrases[p])) {
          hitScore += 2.1;
        }
      }
    }
    if (hitScore > 0) {
      const capped = clamp(hitScore, 0, 3.8);
      out[anchor.dimA] += capped;
      out[anchor.dimB] += capped * 0.72;
    }
  }

  // 6. Affective polarity & relational composite features -> dims [116..127]
  out[116] = out[92] + out[110] - out[96] * 0.4; // warmth/positivity
  out[117] = out[96] + out[90] * 0.35; // tenderness/vulnerability
  out[118] = out[94] + out[106] * 0.8 + out[81] * 0.5; // playful energy
  out[119] = out[98] + out[80] * 1.1; // inquiry pressure
  out[120] = out[100] + out[102] + out[104]; // grounded world-scene reference
  out[121] = out[108] + out[87] * 0.6; // personal continuity / memory
  out[122] = out[112] + out[114] * 0.5; // repair / emotional check-in
  out[123] = out[88] - out[90]; // arrival vs departure
  out[124] = /\b(not|never|no|don't|dont|can't|cant|stop)\b/.test(lower) ? 1.15 : 0; // negation
  out[125] = /\b(please|maybe|kind of|a little|just)\b/.test(lower) ? 0.9 : 0; // softness
  out[126] = /\b(now|here|right now|today|tonight)\b/.test(lower) ? 0.9 : 0; // immediacy
  out[127] = clamp((out[116] - out[124] * 0.8 + out[118] * 0.4) * 0.5, -2, 2); // valence summary

  // L2 normalize to unit hypersphere
  let sq = 0;
  for (let i = 0; i < BUILTIN_EMBED_DIM; i++) {
    sq += out[i] * out[i];
  }
  const invNorm = sq > 1e-10 ? 1 / Math.sqrt(sq) : 1;
  for (let i = 0; i < BUILTIN_EMBED_DIM; i++) {
    out[i] *= invNorm;
  }
  return out;
}

/**
 * Fuses a 768-dim (or arbitrary-dim) Slot 2 neural embedding into the 128-dim built-in
 * representation using deterministic folded projection, preserving L2 normalization.
 */
export function fuseSlot2IntoBuiltIn128(
  builtIn128: Float32Array,
  slot2Vec: Float32Array | number[] | null | undefined,
  slot2Weight = 0.38,
): void {
  if (!slot2Vec || slot2Vec.length < 32 || slot2Weight <= 0) return;
  const wS2 = clamp(slot2Weight, 0, 0.75);
  const wBuilt = 1 - wS2;
  const len = slot2Vec.length;
  let sq = 0;
  for (let i = 0; i < BUILTIN_EMBED_DIM; i++) {
    let folded = 0;
    let count = 0;
    for (let j = i; j < len; j += BUILTIN_EMBED_DIM) {
      const sign = ((j >> 7) & 1) === 0 ? 1 : -1;
      folded += slot2Vec[j] * sign;
      count++;
    }
    const avg = count > 0 ? folded / Math.sqrt(count) : 0;
    const blended = builtIn128[i] * wBuilt + avg * wS2;
    builtIn128[i] = blended;
    sq += blended * blended;
  }
  const invNorm = sq > 1e-10 ? 1 / Math.sqrt(sq) : 1;
  for (let i = 0; i < BUILTIN_EMBED_DIM; i++) {
    builtIn128[i] *= invNorm;
  }
}

interface PersistedCortexPayload {
  v: 1;
  plasticityUpdates: number;
  lastPlasticityReason: string;
  gruH: number[];
  deltaW: number[];
  deltaB: number[];
  hopfieldMeta: HopfieldMemoryMeta[];
  hopfieldKeysQuantized: number[]; // Int8-like scaled [-127..127] for compact storage
}

const DEFAULT_DRIVES: CortexLiveDrives = {
  curiosity: 0.52,
  loneliness: 0.28,
  energy: 0.72,
  affection: 0.55,
  surprise: 0.08,
  timeOfDayNorm: 0.33,
  weatherNorm: 0,
  focusDistanceNorm: 0.45,
};

export class MiBuiltInCortex {
  // ---- Deterministic Base Weights (Float32Array) ----
  // 1. Semantic Projection: 128 -> 32 (4,128 params)
  private readonly wSem = new Float32Array(BUILTIN_SEM_PROJ_DIM * BUILTIN_EMBED_DIM);
  private readonly bSem = new Float32Array(BUILTIN_SEM_PROJ_DIM);

  // 2. Drive Conditioning: 8 -> 32 (288 params)
  private readonly wDrv = new Float32Array(BUILTIN_SEM_PROJ_DIM * BUILTIN_DRIVE_DIM);
  private readonly bDrv = new Float32Array(BUILTIN_SEM_PROJ_DIM);

  // 3. 64-dim Recurrent GRU: input 24 -> hidden 64 (17,088 params)
  private readonly wZ = new Float32Array(BUILTIN_GRU_DIM * BUILTIN_GRU_IN_DIM);
  private readonly uZ = new Float32Array(BUILTIN_GRU_DIM * BUILTIN_GRU_DIM);
  private readonly bZ = new Float32Array(BUILTIN_GRU_DIM);

  private readonly wR = new Float32Array(BUILTIN_GRU_DIM * BUILTIN_GRU_IN_DIM);
  private readonly uR = new Float32Array(BUILTIN_GRU_DIM * BUILTIN_GRU_DIM);
  private readonly bR = new Float32Array(BUILTIN_GRU_DIM);

  private readonly wH = new Float32Array(BUILTIN_GRU_DIM * BUILTIN_GRU_IN_DIM);
  private readonly uH = new Float32Array(BUILTIN_GRU_DIM * BUILTIN_GRU_DIM);
  private readonly bH = new Float32Array(BUILTIN_GRU_DIM);

  // 4. 2-Layer Residual Cortex MLP: 96 -> 128 -> 96 (25,248 params)
  private readonly w1 = new Float32Array(BUILTIN_MLP_H1_DIM * BUILTIN_MLP_IN_DIM);
  private readonly b1 = new Float32Array(BUILTIN_MLP_H1_DIM);
  private readonly ln1Gamma = new Float32Array(BUILTIN_MLP_H1_DIM);
  private readonly ln1Beta = new Float32Array(BUILTIN_MLP_H1_DIM);

  private readonly w2 = new Float32Array(BUILTIN_MLP_H2_DIM * BUILTIN_MLP_H1_DIM);
  private readonly b2 = new Float32Array(BUILTIN_MLP_H2_DIM);
  private readonly ln2Gamma = new Float32Array(BUILTIN_MLP_H2_DIM);
  private readonly ln2Beta = new Float32Array(BUILTIN_MLP_H2_DIM);

  // 5. Multi-Head Output Projection: 96 -> 56 (5,432 params)
  private readonly wHead = new Float32Array(TOTAL_HEAD_OUT * BUILTIN_MLP_H2_DIM);
  private readonly bHead = new Float32Array(TOTAL_HEAD_OUT);

  // 6. Safe Online Plasticity Residual Adapter (952 params, strictly clamped [-0.35, +0.35])
  private readonly deltaW = new Float32Array(TOTAL_HEAD_OUT * BUILTIN_PLASTICITY_POOL_DIM);
  private readonly deltaB = new Float32Array(TOTAL_HEAD_OUT);

  // ---- Recurrent Hidden State & Pre-Allocated Scratch Buffers (ZERO GC) ----
  private readonly gruH = new Float32Array(BUILTIN_GRU_DIM);
  private readonly gruIn = new Float32Array(BUILTIN_GRU_IN_DIM);
  private readonly gruZ = new Float32Array(BUILTIN_GRU_DIM);
  private readonly gruR = new Float32Array(BUILTIN_GRU_DIM);
  private readonly gruCand = new Float32Array(BUILTIN_GRU_DIM);

  private readonly lastEmbed128 = new Float32Array(BUILTIN_EMBED_DIM);
  private readonly scratchEmbed128 = new Float32Array(BUILTIN_EMBED_DIM);
  private readonly sem32 = new Float32Array(BUILTIN_SEM_PROJ_DIM);
  private readonly drv8 = new Float32Array(BUILTIN_DRIVE_DIM);
  private readonly mlpIn96 = new Float32Array(BUILTIN_MLP_IN_DIM);
  private readonly mlpH1 = new Float32Array(BUILTIN_MLP_H1_DIM);
  private readonly mlpH2 = new Float32Array(BUILTIN_MLP_H2_DIM);
  private readonly pool16 = new Float32Array(BUILTIN_PLASTICITY_POOL_DIM);
  private readonly rawHead56 = new Float32Array(TOTAL_HEAD_OUT);

  private readonly outMoe6 = new Float32Array(CORTEX_MOE_TRAITS.length);
  private readonly outRig24 = new Float32Array(CORTEX_RIG_EMOTIONS.length);
  private readonly outAction8 = new Float32Array(CORTEX_ACTION_POLICIES.length);
  private readonly outStrategy16 = new Float32Array(CORTEX_DIALOGUE_STRATEGIES.length);
  private readonly spectrum64 = new Float32Array(64);

  // ---- Modern Hopfield Associative Memory (up to 256 x 128) ----
  private readonly hopfieldKeys = new Float32Array(BUILTIN_HOPFIELD_CAP * BUILTIN_EMBED_DIM);
  private readonly hopfieldScores = new Float32Array(BUILTIN_HOPFIELD_CAP);
  private readonly hopfieldWeights = new Float32Array(BUILTIN_HOPFIELD_CAP);
  private hopfieldMeta: HopfieldMemoryMeta[] = [];

  // ---- Runtime Metadata & Subscription ----
  public readonly paramCount: number;
  public readonly ramKb: number;
  private plasticityUpdates = 0;
  private lastPlasticityReason = 'baseline weights';
  private lastEventLabel = 'initialized';
  private lastForwardMs = 0;
  private lastGruNorm = 0;
  private lastDeltaValence = 0;
  private lastDeltaArousal = 0;
  private lastTopRig: MiEmotionName = 'curious';
  private lastTopAction: CortexActionPolicy = 'wander_meadow';
  private lastTopStrategy: CortexDialogueStrategy = 'quiet_presence';
  private lastHopfieldHits: BuiltInCortexSnapshot['lastHopfieldHits'] = [];
  private snapshot: BuiltInCortexSnapshot;
  private listeners = new Set<() => void>();
  private persistTimer: ReturnType<typeof setTimeout> | null = null;
  private lastAmbientEmitMs = 0;
  private readonly enablePersistence: boolean;

  constructor(options?: { seed?: number; enablePersistence?: boolean }) {
    this.enablePersistence = options?.enablePersistence ?? true;
    const seed = options?.seed ?? 0x4d694331; // 'MiC1'

    this.paramCount =
      this.wSem.length +
      this.bSem.length +
      this.wDrv.length +
      this.bDrv.length +
      this.wZ.length +
      this.uZ.length +
      this.bZ.length +
      this.wR.length +
      this.uR.length +
      this.bR.length +
      this.wH.length +
      this.uH.length +
      this.bH.length +
      this.w1.length +
      this.b1.length +
      this.ln1Gamma.length +
      this.ln1Beta.length +
      this.w2.length +
      this.b2.length +
      this.ln2Gamma.length +
      this.ln2Beta.length +
      this.wHead.length +
      this.bHead.length +
      this.deltaW.length +
      this.deltaB.length;

    // 4 bytes per Float32 parameter
    this.ramKb = Number(((this.paramCount * 4) / 1024).toFixed(1));

    this.initDeterministicWeights(seed);
    this.seedInitialHopfieldAnchors();
    if (this.enablePersistence) {
      this.hydrateFromStorage();
    }

    // Run one initial quiet forward pass (with GRU step + Hopfield priming) so snapshot starts alive
    encodeBuiltInText128('quiet paper meadow breeze carousel butterflies', this.lastEmbed128);
    this.forwardInternal(this.lastEmbed128, DEFAULT_DRIVES, true, 0.72);
    const initHits = this.retrieveHopfield(this.lastEmbed128, 8.0, 4);
    this.lastHopfieldHits = initHits.map((h) => ({
      id: h.meta.id,
      topic: h.meta.topic,
      snippet: h.meta.snippet,
      emotionTag: h.meta.emotionTag,
      landmark: h.meta.landmark,
      attentionPct: Math.round(h.attentionWeight * 100),
      cosinePct: Math.round(clamp(h.cosineSimilarity, 0, 1) * 100),
      ts: h.meta.ts,
    }));
    this.snapshot = this.buildSnapshot();
  }

  private initDeterministicWeights(seed: number): void {
    const rng = mulberry32(seed);
    const fillXavier = (arr: Float32Array, fanIn: number, fanOut: number, scale = 1.0) => {
      const limit = Math.sqrt(6 / (fanIn + fanOut)) * scale;
      for (let i = 0; i < arr.length; i++) {
        arr[i] = (rng() * 2 - 1) * limit;
      }
    };

    fillXavier(this.wSem, BUILTIN_EMBED_DIM, BUILTIN_SEM_PROJ_DIM, 0.95);
    fillXavier(this.wDrv, BUILTIN_DRIVE_DIM, BUILTIN_SEM_PROJ_DIM, 0.85);
    fillXavier(this.wZ, BUILTIN_GRU_IN_DIM, BUILTIN_GRU_DIM, 0.8);
    fillXavier(this.uZ, BUILTIN_GRU_DIM, BUILTIN_GRU_DIM, 0.65);
    fillXavier(this.wR, BUILTIN_GRU_IN_DIM, BUILTIN_GRU_DIM, 0.8);
    fillXavier(this.uR, BUILTIN_GRU_DIM, BUILTIN_GRU_DIM, 0.65);
    fillXavier(this.wH, BUILTIN_GRU_IN_DIM, BUILTIN_GRU_DIM, 0.9);
    fillXavier(this.uH, BUILTIN_GRU_DIM, BUILTIN_GRU_DIM, 0.7);

    // Slight positive bias on update gate z_t encourages smooth emotional inertia
    this.bZ.fill(0.35);
    this.bR.fill(0.1);
    this.bH.fill(0);

    fillXavier(this.w1, BUILTIN_MLP_IN_DIM, BUILTIN_MLP_H1_DIM, 0.9);
    this.ln1Gamma.fill(1.0);
    this.ln1Beta.fill(0);

    fillXavier(this.w2, BUILTIN_MLP_H1_DIM, BUILTIN_MLP_H2_DIM, 0.8);
    this.ln2Gamma.fill(1.0);
    this.ln2Beta.fill(0);

    fillXavier(this.wHead, BUILTIN_MLP_H2_DIM, TOTAL_HEAD_OUT, 0.72);
    this.bHead.fill(0);

    // Semantic-aligned inductive priors so the 14 anchor dims cleanly guide the 32-dim projection
    // and multi-head outputs right out of the box (before any online plasticity updates).
    for (let a = 0; a < SEMANTIC_ANCHORS.length; a++) {
      const anchor = SEMANTIC_ANCHORS[a];
      const projRow = a * 2;
      if (projRow + 1 < BUILTIN_SEM_PROJ_DIM) {
        this.wSem[projRow * BUILTIN_EMBED_DIM + anchor.dimA] += 1.45;
        this.wSem[(projRow + 1) * BUILTIN_EMBED_DIM + anchor.dimB] += 1.25;
      }
    }
    // Map affective summary dims [116..127] into top semantic projection channels [28..31]
    this.wSem[28 * BUILTIN_EMBED_DIM + 116] += 1.5; // warmth
    this.wSem[29 * BUILTIN_EMBED_DIM + 117] += 1.5; // tenderness/sadness
    this.wSem[30 * BUILTIN_EMBED_DIM + 118] += 1.5; // playfulness
    this.wSem[31 * BUILTIN_EMBED_DIM + 119] += 1.5; // curiosity

    // Drive-to-semantic conditioning channels: curiosity, loneliness, energy, affection, surprise
    this.wDrv[28 * BUILTIN_DRIVE_DIM + 3] += 0.9; // affection -> warmth
    this.wDrv[29 * BUILTIN_DRIVE_DIM + 1] += 0.9; // loneliness -> tenderness
    this.wDrv[30 * BUILTIN_DRIVE_DIM + 2] += 0.7; // energy -> playfulness
    this.wDrv[31 * BUILTIN_DRIVE_DIM + 0] += 0.9; // curiosity -> inquiry
    this.wDrv[27 * BUILTIN_DRIVE_DIM + 4] += 1.0; // surprise

    // Inductive head priors linking residual input channels [0..31] (which pass via residual skip
    // straight into mlpH2[0..31]) directly to dialogue strategies, mood, MoE, and actions:
    const linkResidual = (headIdx: number, resChan: number, weight: number) => {
      this.wHead[headIdx * BUILTIN_MLP_H2_DIM + resChan] += weight;
    };

    // Anchor channel mapping (anchor index a -> residual channel a*2)
    // 0:greeting, 1:farewell, 2:affection, 3:teasing, 4:sadness, 5:curiosity,
    // 6:world_objects, 7:drawing, 8:weather, 9:games, 10:memory_name, 11:compliment,
    // 12:apology, 13:feelings_status
    linkResidual(HEAD_OFFSET_STRATEGY + 12, 0, 2.2); // greeting -> greeting_soft
    linkResidual(HEAD_OFFSET_STRATEGY + 13, 2, 2.2); // farewell -> farewell_soft
    linkResidual(HEAD_OFFSET_STRATEGY + 0, 4, 2.1); // affection -> warm_reciprocate
    linkResidual(HEAD_OFFSET_STRATEGY + 1, 22, 1.3); // compliment -> shy_deflect
    linkResidual(HEAD_OFFSET_STRATEGY + 0, 22, 1.5); // compliment -> warm_reciprocate
    linkResidual(HEAD_OFFSET_STRATEGY + 2, 6, 2.2); // teasing -> playful_tease
    linkResidual(HEAD_OFFSET_STRATEGY + 4, 8, 2.4); // sadness -> gentle_comfort
    linkResidual(HEAD_OFFSET_STRATEGY + 3, 10, 1.9); // curiosity -> curious_followup
    linkResidual(HEAD_OFFSET_STRATEGY + 5, 12, 2.0); // world_objects -> share_observation
    linkResidual(HEAD_OFFSET_STRATEGY + 8, 14, 2.3); // drawing -> react_drawing
    linkResidual(HEAD_OFFSET_STRATEGY + 7, 16, 2.3); // weather -> comment_weather
    linkResidual(HEAD_OFFSET_STRATEGY + 15, 18, 2.2); // games -> play_invite
    linkResidual(HEAD_OFFSET_STRATEGY + 6, 20, 2.0); // memory -> recall_memory
    linkResidual(HEAD_OFFSET_STRATEGY + 10, 21, 1.8); // name -> remember_name
    linkResidual(HEAD_OFFSET_STRATEGY + 14, 24, 2.4); // apology -> apology_forgive
    linkResidual(HEAD_OFFSET_STRATEGY + 9, 26, 2.2); // feelings -> answer_feeling

    // Mood trajectory priors (deltaValence = offset 6, deltaArousal = offset 7)
    linkResidual(HEAD_OFFSET_MOOD + 0, 4, 1.2); // affection -> +valence
    linkResidual(HEAD_OFFSET_MOOD + 0, 22, 1.0); // compliment -> +valence
    linkResidual(HEAD_OFFSET_MOOD + 0, 28, 1.1); // warmth -> +valence
    linkResidual(HEAD_OFFSET_MOOD + 0, 8, -0.9); // sadness -> -valence
    linkResidual(HEAD_OFFSET_MOOD + 1, 6, 0.9); // teasing -> +arousal
    linkResidual(HEAD_OFFSET_MOOD + 1, 18, 1.0); // games -> +arousal
    linkResidual(HEAD_OFFSET_MOOD + 1, 27, 1.1); // surprise -> +arousal
    linkResidual(HEAD_OFFSET_MOOD + 1, 2, -0.7); // farewell -> calmer

    // 6-trait MoE priors: 0 playful, 1 shy, 2 lonely, 3 mischievous, 4 dreamy, 5 quirky
    linkResidual(HEAD_OFFSET_MOE + 0, 18, 1.5);
    linkResidual(HEAD_OFFSET_MOE + 0, 30, 1.3);
    linkResidual(HEAD_OFFSET_MOE + 1, 22, 1.3);
    linkResidual(HEAD_OFFSET_MOE + 1, 4, 0.8);
    linkResidual(HEAD_OFFSET_MOE + 2, 8, 1.4);
    linkResidual(HEAD_OFFSET_MOE + 2, 29, 1.3);
    linkResidual(HEAD_OFFSET_MOE + 3, 6, 1.6);
    linkResidual(HEAD_OFFSET_MOE + 4, 16, 1.4);
    linkResidual(HEAD_OFFSET_MOE + 4, 12, 0.8);
    linkResidual(HEAD_OFFSET_MOE + 5, 14, 1.3);
    linkResidual(HEAD_OFFSET_MOE + 5, 31, 1.2);

    // 8 autonomous action priors
    linkResidual(HEAD_OFFSET_ACTION + 1, 12, 1.5); // world_objects -> inspect_landmark
    linkResidual(HEAD_OFFSET_ACTION + 2, 16, 1.1); // weather/sky -> watch_butterfly
    linkResidual(HEAD_OFFSET_ACTION + 3, 4, 1.4); // affection -> approach_user
    linkResidual(HEAD_OFFSET_ACTION + 3, 29, 1.2); // loneliness -> approach_user
    linkResidual(HEAD_OFFSET_ACTION + 4, 14, 1.8); // drawing -> inspect_drawing
    linkResidual(HEAD_OFFSET_ACTION + 5, 18, 1.8); // games -> play_ball
    linkResidual(HEAD_OFFSET_ACTION + 6, 8, 1.3); // sadness -> sit_quietly
    linkResidual(HEAD_OFFSET_ACTION + 7, 16, 1.2); // weather -> ambient_whisper

    // Gentle baseline biases for Mi's dreamy/curious paper-world disposition
    this.bHead[HEAD_OFFSET_RIG + 5] += 0.35; // curious
    this.bHead[HEAD_OFFSET_RIG + 4] += 0.25; // cozy
    this.bHead[HEAD_OFFSET_STRATEGY + 11] += 0.2; // quiet_presence
  }

  private seedInitialHopfieldAnchors(): void {
    const seeds: Array<{
      id: string;
      text: string;
      topic: string;
      emotionTag: string;
      landmark: string;
      snippet: string;
      rewardValence: number;
    }> = [
      {
        id: 'seed_carousel',
        text: 'winding the little wooden music box carousel in the quiet paper meadow',
        topic: 'music box carousel',
        emotionTag: 'cozy',
        landmark: 'carousel',
        snippet: 'the music box hums softest when the breeze slows down',
        rewardValence: 0.65,
      },
      {
        id: 'seed_butterflies',
        text: 'watching pale paper butterflies drift past the lantern and land on my hat',
        topic: 'paper butterflies',
        emotionTag: 'curious',
        landmark: 'tree',
        snippet: 'a butterfly rested near the lantern light earlier',
        rewardValence: 0.72,
      },
      {
        id: 'seed_easel',
        text: 'sketching quiet chalk drawings together on the easel and clearing floor',
        topic: 'chalk drawings',
        emotionTag: 'focused',
        landmark: 'easel',
        snippet: 'chalk lines stay soft on the paper floor after we draw',
        rewardValence: 0.6,
      },
      {
        id: 'seed_drizzle',
        text: 'listening to soft drizzle pattering against puddles and warm glowing lantern',
        topic: 'soft drizzle',
        emotionTag: 'wistful',
        landmark: 'puddle',
        snippet: 'soft rain makes the lantern glow warmer across the puddles',
        rewardValence: 0.35,
      },
    ];

    for (const s of seeds) {
      encodeBuiltInText128(s.text, this.scratchEmbed128);
      this.insertHopfieldVector(this.scratchEmbed128, {
        id: s.id,
        topic: s.topic,
        emotionTag: s.emotionTag,
        landmark: s.landmark,
        snippet: s.snippet,
        rewardValence: s.rewardValence,
        ts: Date.now() - 60_000,
      });
    }
  }

  private writeDrives(drives?: Partial<CortexLiveDrives>): void {
    const d = drives ?? DEFAULT_DRIVES;
    this.drv8[0] = clamp(d.curiosity ?? DEFAULT_DRIVES.curiosity, 0, 1) * 2 - 1;
    this.drv8[1] = clamp(d.loneliness ?? DEFAULT_DRIVES.loneliness, 0, 1) * 2 - 1;
    this.drv8[2] = clamp(d.energy ?? DEFAULT_DRIVES.energy, 0, 1) * 2 - 1;
    this.drv8[3] = clamp(d.affection ?? DEFAULT_DRIVES.affection, 0, 1) * 2 - 1;
    this.drv8[4] = clamp(d.surprise ?? DEFAULT_DRIVES.surprise, 0, 1) * 2 - 1;
    this.drv8[5] = clamp(d.timeOfDayNorm ?? DEFAULT_DRIVES.timeOfDayNorm, 0, 1) * 2 - 1;
    this.drv8[6] = clamp(d.weatherNorm ?? DEFAULT_DRIVES.weatherNorm, 0, 1) * 2 - 1;
    this.drv8[7] = clamp(d.focusDistanceNorm ?? DEFAULT_DRIVES.focusDistanceNorm, 0, 1) * 2 - 1;
  }

  /**
   * Core zero-allocation forward pass (128-dim embed + 8 live drives -> GRU -> Residual MLP -> 5 Heads).
   */
  private forwardInternal(
    embed128: Float32Array,
    drives: Partial<CortexLiveDrives> | undefined,
    updateGru: boolean,
    gruMomentumOverride?: number,
  ): CortexForwardOutput {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.writeDrives(drives);

    // 1. Project 128-dim semantic vector + 8-dim drives -> 32-dim context vector
    const wSem = this.wSem;
    const bSem = this.bSem;
    const wDrv = this.wDrv;
    const bDrv = this.bDrv;
    const sem32 = this.sem32;
    const drv8 = this.drv8;
    for (let i = 0; i < BUILTIN_SEM_PROJ_DIM; i++) {
      let acc = bSem[i] + bDrv[i];
      const sOff = i * BUILTIN_EMBED_DIM;
      for (let j = 0; j < BUILTIN_EMBED_DIM; j += 4) {
        acc +=
          wSem[sOff + j] * embed128[j] +
          wSem[sOff + j + 1] * embed128[j + 1] +
          wSem[sOff + j + 2] * embed128[j + 2] +
          wSem[sOff + j + 3] * embed128[j + 3];
      }
      const dOff = i * BUILTIN_DRIVE_DIM;
      acc +=
        wDrv[dOff] * drv8[0] +
        wDrv[dOff + 1] * drv8[1] +
        wDrv[dOff + 2] * drv8[2] +
        wDrv[dOff + 3] * drv8[3] +
        wDrv[dOff + 4] * drv8[4] +
        wDrv[dOff + 5] * drv8[5] +
        wDrv[dOff + 6] * drv8[6] +
        wDrv[dOff + 7] * drv8[7];
      sem32[i] = Math.tanh(acc);
    }

    // 2. 64-dim Recurrent GRU Cell (true z_t, r_t, h~_t, h_t with gruMomentum modulation)
    const gruH = this.gruH;
    if (updateGru) {
      const gruIn = this.gruIn;
      const gruZ = this.gruZ;
      const gruR = this.gruR;
      const gruCand = this.gruCand;
      const wZ = this.wZ;
      const uZ = this.uZ;
      const bZ = this.bZ;
      const wR = this.wR;
      const uR = this.uR;
      const bR = this.bR;
      const wH = this.wH;
      const uH = this.uH;
      const bH = this.bH;

      for (let i = 0; i < 16; i++) gruIn[i] = sem32[i];
      for (let i = 0; i < BUILTIN_DRIVE_DIM; i++) gruIn[16 + i] = drv8[i];

      const rawMomentum =
        gruMomentumOverride ?? miConfigRef.current.brain.builtInGruMomentum ?? 0.72;
      const momentum = clamp(rawMomentum, 0.2, 0.95);

      for (let i = 0; i < BUILTIN_GRU_DIM; i++) {
        const wOff = i * BUILTIN_GRU_IN_DIM;
        const uOff = i * BUILTIN_GRU_DIM;
        let az = bZ[i];
        let ar = bR[i];
        for (let j = 0; j < BUILTIN_GRU_IN_DIM; j += 4) {
          const x0 = gruIn[j];
          const x1 = gruIn[j + 1];
          const x2 = gruIn[j + 2];
          const x3 = gruIn[j + 3];
          az += wZ[wOff + j] * x0 + wZ[wOff + j + 1] * x1 + wZ[wOff + j + 2] * x2 + wZ[wOff + j + 3] * x3;
          ar += wR[wOff + j] * x0 + wR[wOff + j + 1] * x1 + wR[wOff + j + 2] * x2 + wR[wOff + j + 3] * x3;
        }
        for (let j = 0; j < BUILTIN_GRU_DIM; j += 4) {
          const h0 = gruH[j];
          const h1 = gruH[j + 1];
          const h2 = gruH[j + 2];
          const h3 = gruH[j + 3];
          az += uZ[uOff + j] * h0 + uZ[uOff + j + 1] * h1 + uZ[uOff + j + 2] * h2 + uZ[uOff + j + 3] * h3;
          ar += uR[uOff + j] * h0 + uR[uOff + j + 1] * h1 + uR[uOff + j + 2] * h2 + uR[uOff + j + 3] * h3;
        }
        gruZ[i] = sigmoid(az);
        gruR[i] = sigmoid(ar);
      }

      for (let i = 0; i < BUILTIN_GRU_DIM; i++) {
        const wOff = i * BUILTIN_GRU_IN_DIM;
        const uOff = i * BUILTIN_GRU_DIM;
        let ah = bH[i];
        for (let j = 0; j < BUILTIN_GRU_IN_DIM; j += 4) {
          ah +=
            wH[wOff + j] * gruIn[j] +
            wH[wOff + j + 1] * gruIn[j + 1] +
            wH[wOff + j + 2] * gruIn[j + 2] +
            wH[wOff + j + 3] * gruIn[j + 3];
        }
        for (let j = 0; j < BUILTIN_GRU_DIM; j += 4) {
          ah +=
            uH[uOff + j] * (gruR[j] * gruH[j]) +
            uH[uOff + j + 1] * (gruR[j + 1] * gruH[j + 1]) +
            uH[uOff + j + 2] * (gruR[j + 2] * gruH[j + 2]) +
            uH[uOff + j + 3] * (gruR[j + 3] * gruH[j + 3]);
        }
        gruCand[i] = Math.tanh(ah);
      }

      // Blend GRU gate retention with user-tuned gruMomentum so high momentum holds mood longer
      for (let i = 0; i < BUILTIN_GRU_DIM; i++) {
        const keepGate = clamp(gruZ[i] * 0.45 + momentum * 0.55, 0.15, 0.96);
        gruH[i] = keepGate * gruH[i] + (1 - keepGate) * gruCand[i];
      }
    }

    // Compute GRU hidden norm
    let gruSq = 0;
    for (let i = 0; i < BUILTIN_GRU_DIM; i++) {
      gruSq += gruH[i] * gruH[i];
    }
    this.lastGruNorm = Math.sqrt(gruSq);

    // 3. Assemble Input 96 = [sem32 (32), gruH (64)]
    const mlpIn96 = this.mlpIn96;
    const mlpH1 = this.mlpH1;
    const mlpH2 = this.mlpH2;
    const w1 = this.w1;
    const b1 = this.b1;
    const w2 = this.w2;
    const b2 = this.b2;

    for (let i = 0; i < BUILTIN_SEM_PROJ_DIM; i++) mlpIn96[i] = sem32[i];
    for (let i = 0; i < BUILTIN_GRU_DIM; i++) mlpIn96[BUILTIN_SEM_PROJ_DIM + i] = gruH[i];

    // Layer 1: 96 -> 128 + LayerNorm + GELU (4-way unrolled)
    for (let i = 0; i < BUILTIN_MLP_H1_DIM; i++) {
      let acc = b1[i];
      const off = i * BUILTIN_MLP_IN_DIM;
      for (let j = 0; j < BUILTIN_MLP_IN_DIM; j += 4) {
        acc +=
          w1[off + j] * mlpIn96[j] +
          w1[off + j + 1] * mlpIn96[j + 1] +
          w1[off + j + 2] * mlpIn96[j + 2] +
          w1[off + j + 3] * mlpIn96[j + 3];
      }
      mlpH1[i] = acc;
    }
    layerNormInPlace(mlpH1, this.ln1Gamma, this.ln1Beta, BUILTIN_MLP_H1_DIM);
    for (let i = 0; i < BUILTIN_MLP_H1_DIM; i++) {
      mlpH1[i] = gelu(mlpH1[i]);
    }

    // Layer 2: 128 -> 96 + Residual Skip + LayerNorm + GELU (4-way unrolled)
    for (let i = 0; i < BUILTIN_MLP_H2_DIM; i++) {
      let acc = b2[i];
      const off = i * BUILTIN_MLP_H1_DIM;
      for (let j = 0; j < BUILTIN_MLP_H1_DIM; j += 4) {
        acc +=
          w2[off + j] * mlpH1[j] +
          w2[off + j + 1] * mlpH1[j + 1] +
          w2[off + j + 2] * mlpH1[j + 2] +
          w2[off + j + 3] * mlpH1[j + 3];
      }
      // Residual connection preserves direct semantic + GRU signal cleanly
      mlpH2[i] = acc + mlpIn96[i];
    }
    layerNormInPlace(mlpH2, this.ln2Gamma, this.ln2Beta, BUILTIN_MLP_H2_DIM);
    for (let i = 0; i < BUILTIN_MLP_H2_DIM; i++) {
      mlpH2[i] = gelu(mlpH2[i]);
    }

    // Pool 96 -> 16 for bounded online plasticity residual adapter (6-way block average)
    const pool16 = this.pool16;
    for (let p = 0; p < BUILTIN_PLASTICITY_POOL_DIM; p++) {
      const base = p * 6;
      pool16[p] =
        (mlpH2[base] +
          mlpH2[base + 1] +
          mlpH2[base + 2] +
          mlpH2[base + 3] +
          mlpH2[base + 4] +
          mlpH2[base + 5]) *
        (1 / 6);
    }

    // 4. Multi-Head Outputs (Base Head + Bounded Online Plasticity deltaW/deltaB)
    const wHead = this.wHead;
    const bHead = this.bHead;
    const deltaW = this.deltaW;
    const deltaB = this.deltaB;
    const rawHead56 = this.rawHead56;
    for (let o = 0; o < TOTAL_HEAD_OUT; o++) {
      let acc = bHead[o] + deltaB[o];
      const hOff = o * BUILTIN_MLP_H2_DIM;
      for (let j = 0; j < BUILTIN_MLP_H2_DIM; j += 4) {
        acc +=
          wHead[hOff + j] * mlpH2[j] +
          wHead[hOff + j + 1] * mlpH2[j + 1] +
          wHead[hOff + j + 2] * mlpH2[j + 2] +
          wHead[hOff + j + 3] * mlpH2[j + 3];
      }
      const pOff = o * BUILTIN_PLASTICITY_POOL_DIM;
      for (let j = 0; j < BUILTIN_PLASTICITY_POOL_DIM; j += 4) {
        acc +=
          deltaW[pOff + j] * pool16[j] +
          deltaW[pOff + j + 1] * pool16[j + 1] +
          deltaW[pOff + j + 2] * pool16[j + 2] +
          deltaW[pOff + j + 3] * pool16[j + 3];
      }
      rawHead56[o] = acc;
    }

    // Decode 5 heads
    softmaxSlice(this.rawHead56, HEAD_OFFSET_MOE, CORTEX_MOE_TRAITS.length, this.outMoe6, 0.9);
    const deltaValence = Math.tanh(this.rawHead56[HEAD_OFFSET_MOOD] * 0.45) * 0.35;
    const deltaArousal = Math.tanh(this.rawHead56[HEAD_OFFSET_MOOD + 1] * 0.45) * 0.35;
    const bestRigIdx = softmaxSlice(
      this.rawHead56,
      HEAD_OFFSET_RIG,
      CORTEX_RIG_EMOTIONS.length,
      this.outRig24,
      0.85,
    );
    const bestActionIdx = softmaxSlice(
      this.rawHead56,
      HEAD_OFFSET_ACTION,
      CORTEX_ACTION_POLICIES.length,
      this.outAction8,
      0.9,
    );
    const bestStrategyIdx = softmaxSlice(
      this.rawHead56,
      HEAD_OFFSET_STRATEGY,
      CORTEX_DIALOGUE_STRATEGIES.length,
      this.outStrategy16,
      0.78,
    );

    const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.lastForwardMs = Number(Math.max(0.02, t1 - t0).toFixed(2));
    this.lastDeltaValence = deltaValence;
    this.lastDeltaArousal = deltaArousal;
    this.lastTopRig = CORTEX_RIG_EMOTIONS[bestRigIdx];
    this.lastTopAction = CORTEX_ACTION_POLICIES[bestActionIdx];
    this.lastTopStrategy = CORTEX_DIALOGUE_STRATEGIES[bestStrategyIdx];

    // Refresh combined 64-bin spectrum (128-dim encoder paired + 64-dim GRU activations)
    for (let i = 0; i < 64; i++) {
      const encPair = (Math.abs(embed128[i * 2]) + Math.abs(embed128[i * 2 + 1])) * 1.45;
      const gruAct = Math.abs(this.gruH[i]) * 0.65;
      this.spectrum64[i] = clamp(encPair + gruAct, 0.03, 1.0);
    }

    return {
      moeWeights: {
        playful: this.outMoe6[0],
        shy: this.outMoe6[1],
        lonely: this.outMoe6[2],
        mischievous: this.outMoe6[3],
        dreamy: this.outMoe6[4],
        quirky: this.outMoe6[5],
      },
      deltaValence,
      deltaArousal,
      topRigEmotion: this.lastTopRig,
      rigScores: this.outRig24,
      topActionPolicy: this.lastTopAction,
      actionScores: this.outAction8,
      topStrategy: this.lastTopStrategy,
      strategyScores: this.outStrategy16,
      gruNorm: this.lastGruNorm,
      forwardMs: this.lastForwardMs,
    };
  }

  /**
   * High-frequency zero-GC ambient step called from Mi's reflex loop (~2Hz).
   * Gently nudges GRU and produces live mood/MoE/action biases; emits UI snapshot at most
   * once per 1.2s ONLY while Observatory or Settings is subscribed.
   */
  public stepAmbient(drives: Partial<CortexLiveDrives>, updateGru = false): CortexForwardOutput {
    const out = this.forwardInternal(this.lastEmbed128, drives, updateGru);
    if (updateGru && this.listeners.size > 0) {
      const now = Date.now();
      if (now - this.lastAmbientEmitMs >= 1200) {
        this.lastAmbientEmitMs = now;
        this.emitSnapshot();
      }
    }
    return out;
  }

  /**
   * Process a conversation turn, scene event, touch gesture, or drawing completion.
   * Updates the 128-dim encoder, steps the 64-dim GRU, runs the Residual MLP, and retrieves
   * top Hopfield associative memories in < 2ms.
   */
  public processEvent(params: {
    text: string;
    drives?: Partial<CortexLiveDrives>;
    slot2Embedding?: Float32Array | number[] | null;
    eventLabel?: string;
    storeInHopfield?: boolean;
    hopfieldMeta?: Omit<HopfieldMemoryMeta, 'id' | 'ts'>;
    hopfieldTopK?: number;
    emitUi?: boolean;
  }): {
    output: CortexForwardOutput;
    embedding128: Float32Array;
    hopfieldHits: HopfieldRetrievalHit[];
  } {
    encodeBuiltInText128(params.text, this.lastEmbed128);
    if (params.slot2Embedding && params.slot2Embedding.length >= 32) {
      fuseSlot2IntoBuiltIn128(this.lastEmbed128, params.slot2Embedding, 0.35);
    }

    const output = this.forwardInternal(this.lastEmbed128, params.drives, true);
    const beta = miConfigRef.current.brain.builtInHopfieldBeta ?? 8.0;
    const hopfieldHits = this.retrieveHopfield(
      this.lastEmbed128,
      beta,
      params.hopfieldTopK ?? 4,
    );

    if (params.storeInHopfield && params.hopfieldMeta) {
      this.insertHopfieldVector(this.lastEmbed128, {
        id: `hop_${Date.now()}_${Math.floor(Math.random() * 1000)}`,
        ...params.hopfieldMeta,
        ts: Date.now(),
      });
      this.schedulePersist();
    }

    this.lastEventLabel = params.eventLabel ?? 'event';
    this.lastHopfieldHits = hopfieldHits.map((h) => ({
      id: h.meta.id,
      topic: h.meta.topic,
      snippet: h.meta.snippet,
      emotionTag: h.meta.emotionTag,
      landmark: h.meta.landmark,
      attentionPct: Math.round(h.attentionWeight * 100),
      cosinePct: Math.round(clamp(h.cosineSimilarity, 0, 1) * 100),
      ts: h.meta.ts,
    }));

    if (params.emitUi !== false) {
      this.emitSnapshot();
    }
    // Mirror non-blocking turn into off-thread neural brain worker
    void miBrainWorker.processEventAsync({
      text: params.text,
      valenceHint: params.hopfieldMeta?.rewardValence ?? 0,
    });
    return { output, embedding128: this.lastEmbed128, hopfieldHits };
  }

  /**
   * Stores an episodic memory key (128-dim normalized) into the Modern Hopfield Memory bank.
   * Deduplicates near-identical memories (cosine > 0.94) by refreshing metadata & blending key.
   */
  public storeHopfieldMemory(
    text: string,
    meta: Omit<HopfieldMemoryMeta, 'id' | 'ts'> & { id?: string; ts?: number },
    slot2Embedding?: Float32Array | number[] | null,
  ): void {
    encodeBuiltInText128(text, this.scratchEmbed128);
    if (slot2Embedding && slot2Embedding.length >= 32) {
      fuseSlot2IntoBuiltIn128(this.scratchEmbed128, slot2Embedding, 0.35);
    }
    this.insertHopfieldVector(this.scratchEmbed128, {
      id: meta.id ?? `hop_${Date.now()}_${Math.floor(Math.random() * 1000)}`,
      topic: meta.topic.slice(0, 48),
      emotionTag: meta.emotionTag.slice(0, 24),
      landmark: meta.landmark.slice(0, 24),
      snippet: meta.snippet.slice(0, 110),
      rewardValence: clamp(meta.rewardValence, -1, 1),
      ts: meta.ts ?? Date.now(),
    });
    this.schedulePersist();
    this.emitSnapshot();
  }

  private insertHopfieldVector(vec128: Float32Array, meta: HopfieldMemoryMeta): void {
    const count = this.hopfieldMeta.length;
    // Check for near-duplicate key (cosine > 0.94)
    let dupIdx = -1;
    for (let i = 0; i < count; i++) {
      const off = i * BUILTIN_EMBED_DIM;
      let dot = 0;
      for (let d = 0; d < BUILTIN_EMBED_DIM; d++) {
        dot += this.hopfieldKeys[off + d] * vec128[d];
      }
      if (dot > 0.94 && this.hopfieldMeta[i].topic === meta.topic) {
        dupIdx = i;
        break;
      }
    }

    let slot = dupIdx;
    if (slot < 0) {
      if (count < BUILTIN_HOPFIELD_CAP) {
        slot = count;
        this.hopfieldMeta.push(meta);
      } else {
        // Evict oldest non-seed memory (or slot 0 if all old)
        let oldestIdx = 0;
        let oldestTs = Infinity;
        for (let i = 0; i < count; i++) {
          if (!this.hopfieldMeta[i].id.startsWith('seed_') && this.hopfieldMeta[i].ts < oldestTs) {
            oldestTs = this.hopfieldMeta[i].ts;
            oldestIdx = i;
          }
        }
        slot = oldestIdx;
        this.hopfieldMeta[slot] = meta;
      }
    } else {
      this.hopfieldMeta[slot] = { ...this.hopfieldMeta[slot], ...meta };
    }

    const off = slot * BUILTIN_EMBED_DIM;
    for (let d = 0; d < BUILTIN_EMBED_DIM; d++) {
      this.hopfieldKeys[off + d] = vec128[d];
    }
  }

  /**
   * Continuous Modern Hopfield Attention Retrieval: softmax(beta * K * q).
   * Runs directly over flat Float32Array(256 * 128) in < 0.5ms.
   */
  public retrieveHopfield(
    query128: Float32Array,
    betaOverride?: number,
    topK = 4,
  ): HopfieldRetrievalHit[] {
    const count = this.hopfieldMeta.length;
    if (count === 0) return [];
    const beta = clamp(betaOverride ?? miConfigRef.current.brain.builtInHopfieldBeta ?? 8.0, 1.0, 24.0);

    let maxScaled = -Infinity;
    for (let i = 0; i < count; i++) {
      const off = i * BUILTIN_EMBED_DIM;
      let dot = 0;
      for (let d = 0; d < BUILTIN_EMBED_DIM; d++) {
        dot += this.hopfieldKeys[off + d] * query128[d];
      }
      this.hopfieldScores[i] = dot;
      const scaled = beta * dot;
      if (scaled > maxScaled) maxScaled = scaled;
    }

    let sumExp = 0;
    for (let i = 0; i < count; i++) {
      const e = Math.exp(clamp(beta * this.hopfieldScores[i] - maxScaled, -35, 35));
      this.hopfieldWeights[i] = e;
      sumExp += e;
    }
    const invSum = sumExp > 1e-12 ? 1 / sumExp : 1 / count;
    for (let i = 0; i < count; i++) {
      this.hopfieldWeights[i] *= invSum;
    }

    // Select topK without sorting the full array when small
    const k = Math.min(topK, count);
    const chosen: HopfieldRetrievalHit[] = [];
    for (let pick = 0; pick < k; pick++) {
      let bestIdx = -1;
      let bestW = -1;
      for (let i = 0; i < count; i++) {
        const w = this.hopfieldWeights[i];
        if (w > bestW && !chosen.some((c) => c.index === i)) {
          bestW = w;
          bestIdx = i;
        }
      }
      if (bestIdx >= 0) {
        chosen.push({
          meta: this.hopfieldMeta[bestIdx],
          attentionWeight: this.hopfieldWeights[bestIdx],
          cosineSimilarity: this.hopfieldScores[bestIdx],
          index: bestIdx,
        });
      }
    }
    return chosen;
  }

  /**
   * Safe Online Hebbian / Reward-Modulated Plasticity.
   * Updates only the bounded residual adapter (`deltaW`, `deltaB`) strictly clamped
   * to `[-0.35, +0.35]` with weight decay (`0.995`) on every step so Mi adapts gently
   * without ever diverging or forgetting her core personality.
   */
  public applyPlasticityReward(params: {
    reward: number; // -1..+1
    traitHint?: CortexMoeTrait;
    strategyHint?: CortexDialogueStrategy;
    actionHint?: CortexActionPolicy;
    rigHint?: MiEmotionName;
    reason: string;
    forceEnable?: boolean;
  }): boolean {
    const cfg = miConfigRef.current.brain;
    if (!params.forceEnable && !cfg.builtInPlasticityEnabled) {
      return false;
    }
    const lrScale = clamp(cfg.builtInLearningRate ?? 0.35, 0, 1);
    if (lrScale <= 0.001) return false;

    const reward = clamp(params.reward, -1, 1);
    const eta = 0.045 * lrScale * reward;
    miBrainWorker.applyPlasticity(reward, params.reason);

    // 1. Gentle weight decay across the entire bounded adapter
    for (let i = 0; i < this.deltaW.length; i++) {
      this.deltaW[i] *= BUILTIN_PLASTICITY_DECAY;
    }
    for (let i = 0; i < this.deltaB.length; i++) {
      this.deltaB[i] *= BUILTIN_PLASTICITY_DECAY;
    }

    const nudgeOutput = (outIdx: number, strength: number) => {
      const step = eta * strength;
      const wOff = outIdx * BUILTIN_PLASTICITY_POOL_DIM;
      for (let j = 0; j < BUILTIN_PLASTICITY_POOL_DIM; j++) {
        const next = this.deltaW[wOff + j] + step * this.pool16[j];
        this.deltaW[wOff + j] = clamp(next, -BUILTIN_PLASTICITY_CLAMP, BUILTIN_PLASTICITY_CLAMP);
      }
      this.deltaB[outIdx] = clamp(
        this.deltaB[outIdx] + step * 0.35,
        -BUILTIN_PLASTICITY_CLAMP,
        BUILTIN_PLASTICITY_CLAMP,
      );
    };

    // Mood trajectory reinforcement (valence)
    nudgeOutput(HEAD_OFFSET_MOOD, 0.85);
    // Slight arousal bump on strong surprise/poke or play
    if (Math.abs(reward) > 0.45) {
      nudgeOutput(HEAD_OFFSET_MOOD + 1, reward > 0 ? 0.35 : -0.4);
    }

    if (params.traitHint) {
      const idx = CORTEX_MOE_TRAITS.indexOf(params.traitHint);
      if (idx >= 0) nudgeOutput(HEAD_OFFSET_MOE + idx, 1.0);
    } else {
      // Reinforce currently active top MoE trait proportionally
      let bestTrait = 0;
      for (let i = 1; i < this.outMoe6.length; i++) {
        if (this.outMoe6[i] > this.outMoe6[bestTrait]) bestTrait = i;
      }
      nudgeOutput(HEAD_OFFSET_MOE + bestTrait, 0.75);
    }

    if (params.strategyHint) {
      const idx = CORTEX_DIALOGUE_STRATEGIES.indexOf(params.strategyHint);
      if (idx >= 0) nudgeOutput(HEAD_OFFSET_STRATEGY + idx, 1.15);
    } else {
      const idx = CORTEX_DIALOGUE_STRATEGIES.indexOf(this.lastTopStrategy);
      if (idx >= 0) nudgeOutput(HEAD_OFFSET_STRATEGY + idx, 0.7);
    }

    if (params.actionHint) {
      const idx = CORTEX_ACTION_POLICIES.indexOf(params.actionHint);
      if (idx >= 0) nudgeOutput(HEAD_OFFSET_ACTION + idx, 1.0);
    }

    if (params.rigHint) {
      const idx = CORTEX_RIG_EMOTIONS.indexOf(params.rigHint);
      if (idx >= 0) nudgeOutput(HEAD_OFFSET_RIG + idx, 0.9);
    }

    this.plasticityUpdates += 1;
    this.lastPlasticityReason = params.reason.slice(0, 64);
    this.schedulePersist();
    this.emitSnapshot();
    return true;
  }

  /**
   * Resets online plasticity adapter (`deltaW`, `deltaB`) and GRU working baseline
   * without touching the user's diary, world layout, or Hopfield episodic memories.
   */
  public resetLearnedWeights(): void {
    this.deltaW.fill(0);
    this.deltaB.fill(0);
    this.gruH.fill(0);
    this.plasticityUpdates = 0;
    this.lastPlasticityReason = 'learned weights reset';
    this.forwardInternal(this.lastEmbed128, DEFAULT_DRIVES, false);
    this.schedulePersist();
    this.emitSnapshot();
  }

  /**
   * Returns a read-only view of the live 64-bin combined spectrum
   * (128-dim encoder + 64-dim GRU activations) for the Observatory oscilloscope.
   */
  public getLiveSpectrum64(): Float32Array {
    return this.spectrum64;
  }

  public getLastEmbedding128(): Float32Array {
    return this.lastEmbed128;
  }

  public getGruState(): Float32Array {
    return this.gruH;
  }

  public getDeltaWeightsView(): { deltaW: Float32Array; deltaB: Float32Array } {
    return { deltaW: this.deltaW, deltaB: this.deltaB };
  }

  public getHopfieldCount(): number {
    return this.hopfieldMeta.length;
  }

  public getPlasticityWeightNorm(): number {
    let sq = 0;
    for (let i = 0; i < this.deltaW.length; i++) sq += this.deltaW[i] * this.deltaW[i];
    for (let i = 0; i < this.deltaB.length; i++) sq += this.deltaB[i] * this.deltaB[i];
    return Number(Math.sqrt(sq).toFixed(3));
  }

  public getSnapshot(): BuiltInCortexSnapshot {
    return this.snapshot;
  }

  public subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private buildSnapshot(): BuiltInCortexSnapshot {
    return {
      paramCount: this.paramCount,
      ramKb: this.ramKb,
      lastForwardMs: this.lastForwardMs,
      gruNorm: Number(this.lastGruNorm.toFixed(3)),
      hopfieldCount: this.hopfieldMeta.length,
      hopfieldCapacity: BUILTIN_HOPFIELD_CAP,
      plasticityUpdates: this.plasticityUpdates,
      plasticityWeightNorm: this.getPlasticityWeightNorm(),
      topStrategy: this.lastTopStrategy,
      topAction: this.lastTopAction,
      topRigEmotion: this.lastTopRig,
      moeWeights: {
        playful: Number(this.outMoe6[0].toFixed(3)),
        shy: Number(this.outMoe6[1].toFixed(3)),
        lonely: Number(this.outMoe6[2].toFixed(3)),
        mischievous: Number(this.outMoe6[3].toFixed(3)),
        dreamy: Number(this.outMoe6[4].toFixed(3)),
        quirky: Number(this.outMoe6[5].toFixed(3)),
      },
      moodDelta: {
        valence: Number(this.lastDeltaValence.toFixed(3)),
        arousal: Number(this.lastDeltaArousal.toFixed(3)),
      },
      lastHopfieldHits: this.lastHopfieldHits,
      lastPlasticityReason: this.lastPlasticityReason,
      lastEventLabel: this.lastEventLabel,
      updatedAt: Date.now(),
    };
  }

  private emitSnapshot(): void {
    this.snapshot = this.buildSnapshot();
    this.listeners.forEach((fn) => fn());
  }

  private schedulePersist(): void {
    if (!this.enablePersistence || typeof localStorage === 'undefined') return;
    if (this.persistTimer !== null) return;
    this.persistTimer = setTimeout(() => {
      this.persistTimer = null;
      this.persistNow();
    }, 650);
  }

  private persistNow(): void {
    if (!this.enablePersistence || typeof localStorage === 'undefined') return;
    try {
      const count = this.hopfieldMeta.length;
      const quantized = new Array<number>(count * BUILTIN_EMBED_DIM);
      for (let i = 0; i < count * BUILTIN_EMBED_DIM; i++) {
        quantized[i] = Math.round(clamp(this.hopfieldKeys[i], -1, 1) * 127);
      }
      const payload: PersistedCortexPayload = {
        v: 1,
        plasticityUpdates: this.plasticityUpdates,
        lastPlasticityReason: this.lastPlasticityReason,
        gruH: Array.from(this.gruH, (v) => Number(v.toFixed(4))),
        deltaW: Array.from(this.deltaW, (v) => Number(v.toFixed(4))),
        deltaB: Array.from(this.deltaB, (v) => Number(v.toFixed(4))),
        hopfieldMeta: this.hopfieldMeta,
        hopfieldKeysQuantized: quantized,
      };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch {
      // Ignore storage quota errors gracefully
    }
  }

  private hydrateFromStorage(): void {
    if (typeof localStorage === 'undefined') return;
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw) as Partial<PersistedCortexPayload>;
      if (parsed.v !== 1) return;

      if (typeof parsed.plasticityUpdates === 'number' && Number.isFinite(parsed.plasticityUpdates)) {
        this.plasticityUpdates = Math.max(0, Math.round(parsed.plasticityUpdates));
      }
      if (typeof parsed.lastPlasticityReason === 'string') {
        this.lastPlasticityReason = parsed.lastPlasticityReason.slice(0, 64);
      }
      if (Array.isArray(parsed.gruH) && parsed.gruH.length === BUILTIN_GRU_DIM) {
        for (let i = 0; i < BUILTIN_GRU_DIM; i++) {
          this.gruH[i] = clamp(Number(parsed.gruH[i]) || 0, -2, 2);
        }
      }
      if (Array.isArray(parsed.deltaW) && parsed.deltaW.length === this.deltaW.length) {
        for (let i = 0; i < this.deltaW.length; i++) {
          this.deltaW[i] = clamp(
            Number(parsed.deltaW[i]) || 0,
            -BUILTIN_PLASTICITY_CLAMP,
            BUILTIN_PLASTICITY_CLAMP,
          );
        }
      }
      if (Array.isArray(parsed.deltaB) && parsed.deltaB.length === this.deltaB.length) {
        for (let i = 0; i < this.deltaB.length; i++) {
          this.deltaB[i] = clamp(
            Number(parsed.deltaB[i]) || 0,
            -BUILTIN_PLASTICITY_CLAMP,
            BUILTIN_PLASTICITY_CLAMP,
          );
        }
      }
      if (
        Array.isArray(parsed.hopfieldMeta) &&
        Array.isArray(parsed.hopfieldKeysQuantized) &&
        parsed.hopfieldMeta.length > 0 &&
        parsed.hopfieldKeysQuantized.length === parsed.hopfieldMeta.length * BUILTIN_EMBED_DIM
      ) {
        const cap = Math.min(parsed.hopfieldMeta.length, BUILTIN_HOPFIELD_CAP);
        this.hopfieldMeta = parsed.hopfieldMeta.slice(0, cap);
        for (let i = 0; i < cap * BUILTIN_EMBED_DIM; i++) {
          this.hopfieldKeys[i] = clamp((Number(parsed.hopfieldKeysQuantized[i]) || 0) / 127, -1, 1);
        }
      }
    } catch {
      // Ignore corrupt persisted state
    }
  }
}

export const miBuiltInCortex = new MiBuiltInCortex();

export function useBuiltInCortexSnapshot(): BuiltInCortexSnapshot {
  return useSyncExternalStore(
    (cb) => miBuiltInCortex.subscribe(cb),
    () => miBuiltInCortex.getSnapshot(),
    () => miBuiltInCortex.getSnapshot(),
  );
}

export function formatCortexParamBadge(paramCount: number): string {
  return `${Math.round(paramCount / 1000)}K params`;
}
