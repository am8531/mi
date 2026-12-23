/**
 * Mi's Deep Built-In Neural Cortex (`miBuiltInCortex.ts`)
 * ---------------------------------------------------------
 * Pure-TypeScript, deterministic-seeded (`~1.47M` active Float32Array parameters, `~5.7 MB` RAM)
 * neural cortex that runs with ZERO external model downloads AND continuously drives
 * Mi's subconscious emotions, 12-gate MoE personality, associative memory, and autonomous
 * policy alongside Slot 1/2.
 *
 * Architecture (zero per-frame heap allocations, fused 4-way unrolled loops):
 *  1. Multi-Scale 256-dim Semantic & Affective Encoder:
 *     - Word unigrams (3 projections) + bigrams (2 projections) + char trigrams/4-grams
 *       across 176-dim signed FNV-1a lexical space
 *     - Punctuation, cadence, emphasis (?, !, ..., caps ratio, length, pronouns)
 *     - 24 curated semantic prototype anchor clusters (greeting, farewell, affection,
 *       teasing, sadness/comfort, curiosity/questions, world objects, drawing/art,
 *       weather/sky, games, memory/name, compliments, apologies, feelings/status,
 *       offense/grudge, pride/praise, secrets/whispers, music/carousel, mirror/self,
 *       cozy/rest, wonder/stars, skeptic/debate, nostalgia/time, expression cues)
 *     - 24 affective & relational composite polarity features (negation-aware)
 *     - Exact 3-to-1 folded fusion with Slot 2 768-dim neural embeddings when available
 *  2. 256-dim Deep Recurrent Temporal Working-State GRU Cell (h_t):
 *     - Input 80 [72 semantic projection + 8 live drives] -> Hidden 256 (~259K params)
 *     - True GRU gates (z_t, r_t, h~_t, h_t) with live `gruMomentum` modulation
 *  3. Deep 3-Layer Gated SwiGLU / GELU Residual Cortex MLP (~1.12M params):
 *     - Input 384 [128 semantic+drive projection + 256 GRU state]
 *       -> Layer 1: Gated SwiGLU 384 -> 512 (value + gate + LayerNorm)
 *       -> Layer 2: Gated Residual SwiGLU 512 -> 512 (value + gate + Residual + LayerNorm)
 *       -> Layer 3: Bottleneck Projection 512 -> 384 (+ Residual Skip from Input 384 + LayerNorm + GELU)
 *  4. Expanded 5-Head Multi-Output Decoder + Direct 256-D Semantic Skip (~58K params):
 *     - 12-Gate MoE Personality Logits (Playful, Shy, Lonely, Mischievous, Dreamy, Quirky,
 *       Tender, Proud, Curious, Stubborn, Awe, Serene)
 *     - Continuous Mood Trajectory (deltaValence, deltaArousal)
 *     - 36 Rig Expression Distribution (1-to-1 with expanded 36-state MiEmotionName)
 *     - 12 Autonomous Action Policy Scores
 *     - 24 Intent & Dialogue Strategy Scores
 *  5. 512-Slot Continuous Modern Hopfield Associative Memory (256-dim Softmax Attention):
 *     - Up to 512 episodic keys in flat Float32Array(512 * 256)
 *     - Temperature-scaled softmax(beta * K * q)
 *  6. Safe Online Hebbian / Reward-Modulated Plasticity:
 *     - Bounded 32-pool residual adapter deltaW strictly clamped in [-0.35, +0.35]
 *     - Weight decay 0.995 per update, debounced localStorage persistence, instant reset
 */

import { useSyncExternalStore } from 'react';
import { miConfigRef } from '../config/miTuneConfig';
import type { MiEmotionName } from '../components/MiCharacterModel';
import { miBrainWorker } from './miBrainWorker';

export const BUILTIN_EMBED_DIM = 256;
export const BUILTIN_SEM_PROJ_DIM = 128;
export const BUILTIN_DRIVE_DIM = 8;
export const BUILTIN_GRU_IN_DIM = 80; // 72 semantic + 8 live drives
export const BUILTIN_GRU_DIM = 256;
export const BUILTIN_MLP_IN_DIM = 384; // 128 semantic/drive + 256 GRU
export const BUILTIN_MLP_H1_DIM = 512;
export const BUILTIN_MLP_H2_DIM = 512;
export const BUILTIN_MLP_H3_DIM = 384;
export const BUILTIN_HOPFIELD_CAP = 512;
export const BUILTIN_PLASTICITY_POOL_DIM = 32; // 384 / 32 = 12 exact block pooling
export const BUILTIN_PLASTICITY_CLAMP = 0.35;
export const BUILTIN_PLASTICITY_DECAY = 0.995;

export const CORTEX_MOE_TRAITS = [
  'playful',
  'shy',
  'lonely',
  'mischievous',
  'dreamy',
  'quirky',
  'tender',
  'proud',
  'curious',
  'stubborn',
  'awe',
  'serene',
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
  'proud',
  'affectionate',
  'relieved',
  'playful_cheeky',
  'giggling',
  'nostalgic',
  'melancholy',
  'skeptical',
  'tsundere',
  'vulnerable_teary',
  'serene',
  'starry_eyed',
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
  'wind_carousel',
  'peek_mirror',
  'sketch_doodle',
  'offer_comfort',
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
  'proud_boast',
  'tender_reassure',
  'nostalgic_reflect',
  'skeptical_probe',
  'tsundere_deflect',
  'serene_muse',
  'starry_wonder',
  'firm_boundary',
] as const;
export type CortexDialogueStrategy = (typeof CORTEX_DIALOGUE_STRATEGIES)[number];

const HEAD_OFFSET_MOE = 0;
const HEAD_OFFSET_MOOD = HEAD_OFFSET_MOE + CORTEX_MOE_TRAITS.length; // 12
const HEAD_OFFSET_RIG = HEAD_OFFSET_MOOD + 2; // 14
const HEAD_OFFSET_ACTION = HEAD_OFFSET_RIG + CORTEX_RIG_EMOTIONS.length; // 50
const HEAD_OFFSET_STRATEGY = HEAD_OFFSET_ACTION + CORTEX_ACTION_POLICIES.length; // 62
const TOTAL_HEAD_OUT = HEAD_OFFSET_STRATEGY + CORTEX_DIALOGUE_STRATEGIES.length; // 86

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
  rigScores: Float32Array; // read-only view of 36-dim softmax
  topActionPolicy: CortexActionPolicy;
  actionScores: Float32Array; // read-only view of 12-dim softmax
  topStrategy: CortexDialogueStrategy;
  strategyScores: Float32Array; // read-only view of 24-dim softmax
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

const STORAGE_KEY = 'mi_builtin_cortex_state_v2';

// 24 curated semantic prototype anchor clusters occupying dedicated dims [184..231] (2 dims each)
// plus lexical hash space [0..175], punctuation/cadence features [176..183], and composite cues [232..255].
const SEMANTIC_ANCHORS: ReadonlyArray<{
  id: string;
  dimA: number;
  dimB: number;
  keywords: readonly string[];
  phrases?: readonly string[];
}> = [
  {
    id: 'greeting', // 0
    dimA: 184,
    dimB: 185,
    keywords: ['hi', 'hey', 'hello', 'morning', 'evening', 'yo', 'hiya', 'sup', 'back', 'yumi'],
    phrases: ['good morning', 'good afternoon', 'im back', "i'm back", 'hey mi', 'hi mi', 'hey yumi', 'hi yumi'],
  },
  {
    id: 'farewell', // 1
    dimA: 186,
    dimB: 187,
    keywords: ['bye', 'goodbye', 'goodnight', 'night', 'later', 'leaving', 'cya', 'sleep', 'gtg'],
    phrases: ['see you', 'good night', 'gotta go', 'talk later', 'sweet dreams'],
  },
  {
    id: 'affection', // 2
    dimA: 188,
    dimB: 189,
    keywords: ['love', 'hug', 'pet', 'pat', 'caress', 'warm', 'sweet', 'dear', 'hold', 'cuddle', 'miss', 'heart', 'fond', 'adore'],
    phrases: ['miss you', 'love you', 'missed you', 'stay close', 'good girl', 'glad you are here'],
  },
  {
    id: 'teasing', // 3
    dimA: 190,
    dimB: 191,
    keywords: ['poke', 'boop', 'bonk', 'silly', 'goofy', 'smug', 'tease', 'gremlin', 'short', 'tiny', 'weirdo', 'cheeky', 'haha', 'hehe', 'lol', 'cheat', 'cheater', 'dizzy', 'blep'],
    phrases: ['gotcha', 'too slow', 'funny hat', 'caught you', 'under the cup'],
  },
  {
    id: 'sadness_comfort', // 4
    dimA: 192,
    dimB: 193,
    keywords: ['sad', 'lonely', 'tired', 'exhausted', 'cry', 'crying', 'hurt', 'rough', 'hard', 'anxious', 'stressed', 'down', 'empty', 'alone', 'heavy', 'scared', 'worried', 'void', 'nothing'],
    phrases: ['bad day', 'rough day', 'long day', 'feel awful', 'not okay', 'miss home', 'nothing here', 'white void'],
  },
  {
    id: 'curiosity_question', // 5
    dimA: 194,
    dimB: 195,
    keywords: ['what', 'why', 'how', 'where', 'who', 'wonder', 'curious', 'think', 'know', 'explain', 'tell', 'looking', 'doing', 'see'],
    phrases: ['what are you', 'what do you', 'how do you', 'tell me', 'looking at', 'do you see'],
  },
  {
    id: 'world_objects', // 6
    dimA: 196,
    dimB: 197,
    keywords: ['lamp', 'lantern', 'tree', 'pine', 'bench', 'gazebo', 'butterfly', 'butterflies', 'puddle', 'sprout', 'flower', 'crayon', 'books', 'mailbox', 'letter', 'postcard', 'ball', 'block', 'blocks', 'hat', 'ribbon', 'fence', 'grass', 'clearing', 'meadow', 'disc'],
    phrases: ['paper tree', 'blue butterfly', 'over there', 'pine tree', 'crayon flower'],
  },
  {
    id: 'drawing_art', // 7
    dimA: 198,
    dimB: 199,
    keywords: ['draw', 'drawing', 'sketch', 'paint', 'brush', 'easel', 'canvas', 'doodle', 'crayon', 'chalk', 'color', 'picture', 'art', 'chalkboard'],
    phrases: ['i drew', 'look at my', 'my drawing', 'draw something', 'floor drawing'],
  },
  {
    id: 'weather_sky', // 8
    dimA: 200,
    dimB: 201,
    keywords: ['rain', 'drizzle', 'breeze', 'wind', 'petals', 'sky', 'sun', 'dusk', 'dawn', 'sunset', 'cloud', 'clouds', 'weather', 'chilly', 'snow', 'snowing', 'winter', 'cold', 'footprint', 'footprints'],
    phrases: ['the sky', 'the rain', 'at night', 'night sky', 'snowing again', 'in the snow'],
  },
  {
    id: 'games_play', // 9
    dimA: 202,
    dimB: 203,
    keywords: ['play', 'game', 'catch', 'kick', 'toss', 'guess', 'hangman', 'tictactoe', 'hide', 'seek', 'chase', 'fun', 'bored', 'toy', 'cup', 'cups', 'shell', 'shuffle', 'count', 'counting'],
    phrases: ['tic tac toe', 'hide and seek', 'play a game', 'kick the ball', 'play with me', 'shell game', 'three cups'],
  },
  {
    id: 'memory_name', // 10
    dimA: 204,
    dimB: 205,
    keywords: ['remember', 'memory', 'recall', 'forgot', 'forget', 'name', 'called', 'before', 'earlier', 'yesterday', 'promised', 'diary'],
    phrases: ['my name is', 'call me', 'whats my name', "what's my name", 'do you remember', 'remember when', 'know my name'],
  },
  {
    id: 'compliment', // 11
    dimA: 206,
    dimB: 207,
    keywords: ['cute', 'pretty', 'adorable', 'smart', 'clever', 'lovely', 'nice', 'good', 'best', 'beautiful', 'wonderful', 'awesome', 'gentle', 'kind'],
    phrases: ['you look', 'so cute', 'very cute', 'really smart', 'good job', 'like your'],
  },
  {
    id: 'apology', // 12
    dimA: 208,
    dimB: 209,
    keywords: ['sorry', 'apologize', 'forgive', 'oops', 'accident', 'mybad', 'pardon', 'regret'],
    phrases: ['my bad', 'i am sorry', "i'm sorry", 'didnt mean', "didn't mean", 'forgive me'],
  },
  {
    id: 'feelings_status', // 13
    dimA: 210,
    dimB: 211,
    keywords: ['feel', 'feeling', 'mood', 'okay', 'alright', 'happy', 'angry', 'mad', 'sulky', 'pouty', 'sleepy', 'shy', 'nervous'],
    phrases: ['how are you', 'how do you feel', 'are you okay', 'are you mad', 'are you sad', 'are you sleepy'],
  },
  {
    id: 'offense_grudge', // 14
    dimA: 212,
    dimB: 213,
    keywords: ['stupid', 'dumb', 'ugly', 'annoying', 'hate', 'idiot', 'boring', 'useless', 'mean', 'shut', 'worst', 'loser', 'suck'],
    phrases: ['shut up', 'go away', 'leave me alone', 'hate you', 'you suck', 'so annoying'],
  },
  {
    id: 'pride_praise', // 15
    dimA: 214,
    dimB: 215,
    keywords: ['proud', 'genius', 'brilliant', 'talented', 'impressive', 'amazing', 'won', 'victory', 'nailed', 'champion', 'masterpiece', 'skilled'],
    phrases: ['so proud', 'proud of you', 'you did it', 'you won', 'well done', 'nicely done'],
  },
  {
    id: 'secrets_whispers', // 16
    dimA: 216,
    dimB: 217,
    keywords: ['secret', 'whisper', 'promise', 'confess', 'shh', 'quietly', 'trust', 'hide', 'hidden', 'mystery'],
    phrases: ['between us', 'keep a secret', 'dont tell', "don't tell", 'tell you something'],
  },
  {
    id: 'music_carousel', // 17
    dimA: 218,
    dimB: 219,
    keywords: ['carousel', 'music', 'melody', 'song', 'tune', 'waltz', 'dance', 'spin', 'chime', 'hum', 'sing', 'lullaby', 'wind'],
    phrases: ['music box', 'play the carousel', 'wind it up', 'spin the carousel', 'nice melody'],
  },
  {
    id: 'mirror_self', // 18
    dimA: 220,
    dimB: 221,
    keywords: ['mirror', 'reflection', 'yourself', 'copy', 'copying', 'cloak', 'hair', 'bangs', 'eyes', 'bow', 'outfit', 'dress'],
    phrases: ['in the mirror', 'look at yourself', 'who are you', 'see yourself'],
  },
  {
    id: 'cozy_rest', // 19
    dimA: 222,
    dimB: 223,
    keywords: ['tea', 'cozy', 'calm', 'peaceful', 'serene', 'still', 'safe', 'home', 'soft', 'relax', 'breathe', 'quiet', 'settled', 'relieved'],
    phrases: ['feel safe', 'so peaceful', 'nice and quiet', 'deep breath', 'stay right here'],
  },
  {
    id: 'wonder_stars', // 20
    dimA: 224,
    dimB: 225,
    keywords: ['star', 'stars', 'moon', 'magic', 'sparkle', 'glow', 'glowing', 'dream', 'floating', 'firefly', 'shimmer', 'glisten', 'galaxy'],
    phrases: ['so bright', 'look at the stars', 'like magic', 'so pretty'],
  },
  {
    id: 'skeptic_debate', // 21
    dimA: 226,
    dimB: 227,
    keywords: ['really', 'doubt', 'sure', 'prove', 'suspicious', 'weird', 'huh', 'seriously', 'liar', 'lying', 'excuse', 'wait'],
    phrases: ['are you sure', 'wait a second', 'hold on', 'no way', 'i doubt it'],
  },
  {
    id: 'nostalgia_time', // 22
    dimA: 228,
    dimB: 229,
    keywords: ['nostalgic', 'always', 'forever', 'ago', 'past', 'old', 'first', 'time', 'moment', 'moments', 'days', 'memories'],
    phrases: ['used to', 'long ago', 'first time', 'good old', 'stay forever'],
  },
  {
    id: 'expression_cue', // 23
    dimA: 230,
    dimB: 231,
    keywords: ['smile', 'grin', 'blush', 'pout', 'wink', 'laugh', 'giggle', 'cry', 'tears', 'stare', 'glare', 'face', 'expression'],
    phrases: ['smug grin', 'make a face', 'give me a smile', 'let me see'],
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

function silu(x: number): number {
  return x * sigmoid(x);
}

function gelu(x: number): number {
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
 * Multi-Scale 256-dim Built-In Semantic & Affective Encoder.
 * Writes directly into `out` (length 256, or gracefully falls back if caller passes 128)
 * with zero output allocation.
 */
export function encodeBuiltInText256(text: string, out: Float32Array): Float32Array {
  out.fill(0);
  const dim = out.length;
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

  const hashSpace = dim >= 256 ? 176 : Math.max(32, Math.floor(dim * 0.62));

  // 1. Word unigrams -> 3 hashed signed projections across lexical space [0..175]
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const h1 = fnv1a32(`u:${tok}`);
    const h2 = fnv1a32(`u2:${tok}`);
    const h3 = fnv1a32(`u3:${tok}`);
    const w = tok.length >= 4 ? 1.18 : 0.76;
    out[h1 % hashSpace] += ((h1 & 0x100) !== 0 ? 1 : -1) * w;
    out[h2 % hashSpace] += ((h2 & 0x200) !== 0 ? 1 : -1) * (w * 0.65);
    out[h3 % hashSpace] += ((h3 & 0x400) !== 0 ? 1 : -1) * (w * 0.42);

    // 2. Character trigrams + 4-grams for typo & morphology resilience
    const padded = `^${tok}$`;
    for (let c = 0; c <= padded.length - 3; c++) {
      const tri = padded.slice(c, c + 3);
      const ht = fnv1a32(`t:${tri}`);
      out[ht % hashSpace] += ((ht & 0x80) !== 0 ? 1 : -1) * 0.24;
      if (c <= padded.length - 4) {
        const quad = padded.slice(c, c + 4);
        const hq = fnv1a32(`q:${quad}`);
        out[hq % hashSpace] += ((hq & 0x40) !== 0 ? 1 : -1) * 0.2;
      }
    }
  }

  // 3. Word bigrams -> 2 hashed signed projections across lexical space [0..175]
  for (let i = 0; i < tokens.length - 1; i++) {
    const bg = `${tokens[i]}_${tokens[i + 1]}`;
    const hb1 = fnv1a32(`b:${bg}`);
    const hb2 = fnv1a32(`b2:${bg}`);
    out[hb1 % hashSpace] += ((hb1 & 0x400) !== 0 ? 1 : -1) * 0.94;
    out[hb2 % hashSpace] += ((hb2 & 0x800) !== 0 ? 1 : -1) * 0.52;
  }

  // 4. Punctuation, cadence, emphasis & length features -> dims [176..183]
  if (dim >= 256) {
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
    const normLen = clamp(tokens.length / 18, 0, 1);

    out[176] = clamp(qCount * 1.15, 0, 2.2); // questioning cadence
    out[177] = clamp(exCount * 0.95, 0, 2.2); // excitement / emphasis
    out[178] = hasEllipsis ? 1.35 : 0; // trailing / poetic / hesitant cadence
    out[179] = capsRatio > 0.45 ? 1.25 : capsRatio * 1.1; // shouting / high emphasis
    out[180] = normLen * 1.2; // utterance length
    out[181] = tokens.length <= 2 ? 1.1 : 0; // crisp short utterance
    out[182] = /\b(you|your|mi|yumi)\b/.test(lower) ? 0.95 : 0; // directed at Mi
    out[183] = /\b(i|me|my|im|i'm)\b/.test(lower) ? 0.95 : 0; // user self-disclosure

    // 5. 24 curated semantic prototype anchor clusters -> dims [184..231]
    const tokenSet = new Set(tokens);
    for (let a = 0; a < SEMANTIC_ANCHORS.length; a++) {
      const anchor = SEMANTIC_ANCHORS[a];
      let hitScore = 0;
      for (let k = 0; k < anchor.keywords.length; k++) {
        if (tokenSet.has(anchor.keywords[k])) {
          hitScore += 1.4;
        }
      }
      if (anchor.phrases) {
        for (let p = 0; p < anchor.phrases.length; p++) {
          if (lower.includes(anchor.phrases[p])) {
            hitScore += 2.25;
          }
        }
      }
      if (hitScore > 0) {
        const capped = clamp(hitScore, 0, 4.0);
        out[anchor.dimA] += capped;
        out[anchor.dimB] += capped * 0.74;
      }
    }

    // 6. 24 rich affective polarity & relational composite features -> dims [232..255]
    const hasNegation = /\b(not|never|no|don't|dont|can't|cant|won't|wont|stop|isnt|isn't)\b/.test(lower);
    const hasSoftener = /\b(please|maybe|kind of|a little|just|softly|gently)\b/.test(lower);
    const hasImmediacy = /\b(now|here|right now|today|tonight)\b/.test(lower);

    out[232] = out[188] + out[206] + out[214] * 0.7 - out[212] * 1.2 - out[192] * 0.4; // warmth/positivity
    out[233] = out[192] + out[186] * 0.35 + out[228] * 0.45; // tenderness/vulnerability
    out[234] = out[190] + out[202] * 0.85 + out[177] * 0.55; // playful energy
    out[235] = out[194] + out[176] * 1.15 + out[226] * 0.5; // inquiry pressure
    out[236] = out[196] + out[198] + out[200] + out[218] + out[220]; // grounded world-scene reference
    out[237] = out[204] + out[228] * 0.7 + out[183] * 0.55; // personal continuity / memory
    out[238] = out[208] + out[210] * 0.5; // repair / emotional check-in
    out[239] = out[184] - out[186]; // arrival vs departure
    out[240] = hasNegation ? 1.15 : 0; // negation
    out[241] = hasSoftener ? 0.95 : 0; // softness / politeness
    out[242] = hasImmediacy ? 0.95 : 0; // immediacy
    out[243] = out[212] * (hasNegation ? 0.45 : 1.25); // offense / grudge pressure
    out[244] = out[214] + out[206] * 0.55; // pride / praise boost
    out[245] = out[216] + out[178] * 0.65; // intimacy / whisper secret
    out[246] = out[218] + out[224] * 0.45; // musical / lyrical uplift
    out[247] = out[220] + out[182] * 0.55; // self-reflection / mirror focus
    out[248] = out[222] + out[241] * 0.5; // serenity / calm grounding
    out[249] = out[224] + out[198] * 0.45; // starry wonder / awe
    out[250] = out[226] + (hasNegation && out[176] > 0 ? 0.8 : 0); // skeptical tension
    out[251] = out[228] + out[204] * 0.5; // nostalgia / time depth
    out[252] = out[230] + out[190] * 0.4; // expressive/facial request cue
    out[253] = out[188] * 0.7 + out[222] * 0.7; // safe emotional bond
    out[254] = clamp((out[232] - out[243] * 1.1 - out[240] * 0.5 + out[234] * 0.4) * 0.5, -2, 2); // valence summary
    out[255] = clamp((out[234] + out[249] + out[243] + out[177] - out[248] * 0.8) * 0.45, -2, 2); // arousal summary
  }

  // L2 normalize to unit hypersphere
  let sq = 0;
  for (let i = 0; i < dim; i++) {
    sq += out[i] * out[i];
  }
  const invNorm = sq > 1e-10 ? 1 / Math.sqrt(sq) : 1;
  for (let i = 0; i < dim; i++) {
    out[i] *= invNorm;
  }
  return out;
}

/** Backwards-compatible alias operating directly on `out.length` (256 by default). */
export const encodeBuiltInText128 = encodeBuiltInText256;

/**
 * Fuses a 768-dim (or arbitrary-dim) Slot 2 neural embedding into the 256-dim built-in
 * representation using exact folded projection (`768 / 256 = 3`), preserving L2 normalization.
 */
export function fuseSlot2IntoBuiltIn256(
  builtInVec: Float32Array,
  slot2Vec: Float32Array | number[] | null | undefined,
  slot2Weight = 0.38,
): void {
  if (!slot2Vec || slot2Vec.length < 32 || slot2Weight <= 0) return;
  const dim = builtInVec.length;
  const wS2 = clamp(slot2Weight, 0, 0.75);
  const wBuilt = 1 - wS2;
  const len = slot2Vec.length;
  let sq = 0;
  for (let i = 0; i < dim; i++) {
    let folded = 0;
    let count = 0;
    for (let j = i; j < len; j += dim) {
      const sign = ((j >> 8) & 1) === 0 ? 1 : -1;
      folded += slot2Vec[j] * sign;
      count++;
    }
    const avg = count > 0 ? folded / Math.sqrt(count) : 0;
    const blended = builtInVec[i] * wBuilt + avg * wS2;
    builtInVec[i] = blended;
    sq += blended * blended;
  }
  const invNorm = sq > 1e-10 ? 1 / Math.sqrt(sq) : 1;
  for (let i = 0; i < dim; i++) {
    builtInVec[i] *= invNorm;
  }
}

/** Backwards-compatible alias for Slot 2 embedding fusion. */
export const fuseSlot2IntoBuiltIn128 = fuseSlot2IntoBuiltIn256;

interface PersistedCortexPayload {
  v: 2;
  plasticityUpdates: number;
  lastPlasticityReason: string;
  gruH: number[];
  deltaW: number[];
  deltaB: number[];
  hopfieldMeta: HopfieldMemoryMeta[];
  hopfieldKeysB64: string;
}

function int8ToBase64(arr: Int8Array): string {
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

function base64ToInt8(b64: string, expectedLen: number): Int8Array | null {
  try {
    let bytes: Uint8Array;
    if (typeof Buffer !== 'undefined') {
      const buf = Buffer.from(b64, 'base64');
      bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    } else {
      const bin = atob(b64);
      bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    }
    if (bytes.byteLength !== expectedLen) return null;
    return new Int8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  } catch {
    return null;
  }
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
  // ---- Deterministic Base Weights (Float32Array, ~1.47M total active params) ----
  // 1. Semantic Projection: 256 -> 128 (32,896 params)
  private readonly wSem = new Float32Array(BUILTIN_SEM_PROJ_DIM * BUILTIN_EMBED_DIM);
  private readonly bSem = new Float32Array(BUILTIN_SEM_PROJ_DIM);

  // 2. Drive Conditioning: 8 -> 128 (1,152 params)
  private readonly wDrv = new Float32Array(BUILTIN_SEM_PROJ_DIM * BUILTIN_DRIVE_DIM);
  private readonly bDrv = new Float32Array(BUILTIN_SEM_PROJ_DIM);

  // 3. 256-dim Deep Recurrent GRU: input 80 -> hidden 256 (258,816 params)
  private readonly wZ = new Float32Array(BUILTIN_GRU_DIM * BUILTIN_GRU_IN_DIM);
  private readonly uZ = new Float32Array(BUILTIN_GRU_DIM * BUILTIN_GRU_DIM);
  private readonly bZ = new Float32Array(BUILTIN_GRU_DIM);

  private readonly wR = new Float32Array(BUILTIN_GRU_DIM * BUILTIN_GRU_IN_DIM);
  private readonly uR = new Float32Array(BUILTIN_GRU_DIM * BUILTIN_GRU_DIM);
  private readonly bR = new Float32Array(BUILTIN_GRU_DIM);

  private readonly wH = new Float32Array(BUILTIN_GRU_DIM * BUILTIN_GRU_IN_DIM);
  private readonly uH = new Float32Array(BUILTIN_GRU_DIM * BUILTIN_GRU_DIM);
  private readonly bH = new Float32Array(BUILTIN_GRU_DIM);

  // 4. Deep 3-Layer Gated SwiGLU / GELU Residual Cortex MLP (~1,119,360 params)
  // Layer 1: Gated SwiGLU 384 -> 512 (395,264 params)
  private readonly w1 = new Float32Array(BUILTIN_MLP_H1_DIM * BUILTIN_MLP_IN_DIM);
  private readonly b1 = new Float32Array(BUILTIN_MLP_H1_DIM);
  private readonly w1Gate = new Float32Array(BUILTIN_MLP_H1_DIM * BUILTIN_MLP_IN_DIM);
  private readonly b1Gate = new Float32Array(BUILTIN_MLP_H1_DIM);
  private readonly ln1Gamma = new Float32Array(BUILTIN_MLP_H1_DIM);
  private readonly ln1Beta = new Float32Array(BUILTIN_MLP_H1_DIM);

  // Layer 2: Gated Residual SwiGLU 512 -> 512 (526,336 params)
  private readonly w2 = new Float32Array(BUILTIN_MLP_H2_DIM * BUILTIN_MLP_H1_DIM);
  private readonly b2 = new Float32Array(BUILTIN_MLP_H2_DIM);
  private readonly w2Gate = new Float32Array(BUILTIN_MLP_H2_DIM * BUILTIN_MLP_H1_DIM);
  private readonly b2Gate = new Float32Array(BUILTIN_MLP_H2_DIM);
  private readonly ln2Gamma = new Float32Array(BUILTIN_MLP_H2_DIM);
  private readonly ln2Beta = new Float32Array(BUILTIN_MLP_H2_DIM);

  // Layer 3: Bottleneck Residual Projection 512 -> 384 (197,760 params)
  private readonly w3 = new Float32Array(BUILTIN_MLP_H3_DIM * BUILTIN_MLP_H2_DIM);
  private readonly b3 = new Float32Array(BUILTIN_MLP_H3_DIM);
  private readonly ln3Gamma = new Float32Array(BUILTIN_MLP_H3_DIM);
  private readonly ln3Beta = new Float32Array(BUILTIN_MLP_H3_DIM);

  // 5. Multi-Head Output Projection + Direct 256-D Semantic Skip (55,126 params)
  private readonly wHead = new Float32Array(TOTAL_HEAD_OUT * BUILTIN_MLP_H3_DIM);
  private readonly bHead = new Float32Array(TOTAL_HEAD_OUT);
  private readonly wSkip = new Float32Array(TOTAL_HEAD_OUT * BUILTIN_EMBED_DIM);

  // 6. Safe Online Plasticity Residual Adapter (2,838 params, strictly clamped [-0.35, +0.35])
  private readonly deltaW = new Float32Array(TOTAL_HEAD_OUT * BUILTIN_PLASTICITY_POOL_DIM);
  private readonly deltaB = new Float32Array(TOTAL_HEAD_OUT);

  // ---- Recurrent Hidden State & Pre-Allocated Scratch Buffers (ZERO GC) ----
  private readonly gruH = new Float32Array(BUILTIN_GRU_DIM);
  private readonly gruIn = new Float32Array(BUILTIN_GRU_IN_DIM);
  private readonly gruZ = new Float32Array(BUILTIN_GRU_DIM);
  private readonly gruR = new Float32Array(BUILTIN_GRU_DIM);
  private readonly gruCand = new Float32Array(BUILTIN_GRU_DIM);

  private readonly lastEmbed256 = new Float32Array(BUILTIN_EMBED_DIM);
  private readonly scratchEmbed256 = new Float32Array(BUILTIN_EMBED_DIM);
  private readonly sem128 = new Float32Array(BUILTIN_SEM_PROJ_DIM);
  private readonly drv8 = new Float32Array(BUILTIN_DRIVE_DIM);
  private readonly mlpIn384 = new Float32Array(BUILTIN_MLP_IN_DIM);
  private readonly mlpH1 = new Float32Array(BUILTIN_MLP_H1_DIM);
  private readonly mlpH2 = new Float32Array(BUILTIN_MLP_H2_DIM);
  private readonly mlpH3 = new Float32Array(BUILTIN_MLP_H3_DIM);
  private readonly pool32 = new Float32Array(BUILTIN_PLASTICITY_POOL_DIM);
  private readonly rawHead = new Float32Array(TOTAL_HEAD_OUT);

  private readonly outMoe = new Float32Array(CORTEX_MOE_TRAITS.length);
  private readonly outRig = new Float32Array(CORTEX_RIG_EMOTIONS.length);
  private readonly outAction = new Float32Array(CORTEX_ACTION_POLICIES.length);
  private readonly outStrategy = new Float32Array(CORTEX_DIALOGUE_STRATEGIES.length);
  private readonly spectrum64 = new Float32Array(64);

  // ---- Modern Hopfield Associative Memory (up to 512 x 256) ----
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
    const seed = options?.seed ?? 0x4d694332; // 'MiC2'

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
      this.w1Gate.length +
      this.b1Gate.length +
      this.ln1Gamma.length +
      this.ln1Beta.length +
      this.w2.length +
      this.b2.length +
      this.w2Gate.length +
      this.b2Gate.length +
      this.ln2Gamma.length +
      this.ln2Beta.length +
      this.w3.length +
      this.b3.length +
      this.ln3Gamma.length +
      this.ln3Beta.length +
      this.wHead.length +
      this.bHead.length +
      this.wSkip.length +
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
    encodeBuiltInText256('quiet paper meadow breeze carousel butterflies', this.lastEmbed256);
    this.forwardInternal(this.lastEmbed256, DEFAULT_DRIVES, true, 0.72);
    const initHits = this.retrieveHopfield(this.lastEmbed256, 8.0, 4);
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

    fillXavier(this.wSem, BUILTIN_EMBED_DIM, BUILTIN_SEM_PROJ_DIM, 0.85);
    fillXavier(this.wDrv, BUILTIN_DRIVE_DIM, BUILTIN_SEM_PROJ_DIM, 0.78);
    fillXavier(this.wZ, BUILTIN_GRU_IN_DIM, BUILTIN_GRU_DIM, 0.75);
    fillXavier(this.uZ, BUILTIN_GRU_DIM, BUILTIN_GRU_DIM, 0.58);
    fillXavier(this.wR, BUILTIN_GRU_IN_DIM, BUILTIN_GRU_DIM, 0.75);
    fillXavier(this.uR, BUILTIN_GRU_DIM, BUILTIN_GRU_DIM, 0.58);
    fillXavier(this.wH, BUILTIN_GRU_IN_DIM, BUILTIN_GRU_DIM, 0.82);
    fillXavier(this.uH, BUILTIN_GRU_DIM, BUILTIN_GRU_DIM, 0.62);

    // Positive bias on update gate z_t encourages smooth emotional inertia
    this.bZ.fill(0.4);
    this.bR.fill(0.12);
    this.bH.fill(0);

    fillXavier(this.w1, BUILTIN_MLP_IN_DIM, BUILTIN_MLP_H1_DIM, 0.78);
    fillXavier(this.w1Gate, BUILTIN_MLP_IN_DIM, BUILTIN_MLP_H1_DIM, 0.72);
    this.b1Gate.fill(0.25);
    this.ln1Gamma.fill(1.0);
    this.ln1Beta.fill(0);

    fillXavier(this.w2, BUILTIN_MLP_H1_DIM, BUILTIN_MLP_H2_DIM, 0.65);
    fillXavier(this.w2Gate, BUILTIN_MLP_H1_DIM, BUILTIN_MLP_H2_DIM, 0.65);
    this.b2Gate.fill(0.25);
    this.ln2Gamma.fill(1.0);
    this.ln2Beta.fill(0);

    fillXavier(this.w3, BUILTIN_MLP_H2_DIM, BUILTIN_MLP_H3_DIM, 0.65);
    this.ln3Gamma.fill(1.0);
    this.ln3Beta.fill(0);

    fillXavier(this.wHead, BUILTIN_MLP_H3_DIM, TOTAL_HEAD_OUT, 0.55);
    fillXavier(this.wSkip, BUILTIN_EMBED_DIM, TOTAL_HEAD_OUT, 0.08);
    this.bHead.fill(0);

    // Semantic-aligned inductive priors mapping all 24 anchor clusters into dedicated
    // semantic projection channels [0..47] so the deep residual skip carries crisp meaning
    for (let a = 0; a < SEMANTIC_ANCHORS.length; a++) {
      const anchor = SEMANTIC_ANCHORS[a];
      const projRow = a * 2;
      if (projRow + 1 < BUILTIN_SEM_PROJ_DIM) {
        this.wSem[projRow * BUILTIN_EMBED_DIM + anchor.dimA] += 1.55;
        this.wSem[(projRow + 1) * BUILTIN_EMBED_DIM + anchor.dimB] += 1.3;
      }
    }
    // Map affective summary dims [232..255] into projection channels [48..71]
    for (let k = 0; k < 24; k++) {
      this.wSem[(48 + k) * BUILTIN_EMBED_DIM + (232 + k)] += 1.45;
    }

    // Drive-to-semantic conditioning channels [72..79] + affective synergy
    for (let d = 0; d < BUILTIN_DRIVE_DIM; d++) {
      this.wDrv[(72 + d) * BUILTIN_DRIVE_DIM + d] += 1.35;
    }
    this.wDrv[48 * BUILTIN_DRIVE_DIM + 3] += 0.95; // affection -> warmth
    this.wDrv[49 * BUILTIN_DRIVE_DIM + 1] += 0.95; // loneliness -> tenderness/sadness
    this.wDrv[50 * BUILTIN_DRIVE_DIM + 2] += 0.8; // energy -> playfulness
    this.wDrv[51 * BUILTIN_DRIVE_DIM + 0] += 0.95; // curiosity -> inquiry
    this.wDrv[65 * BUILTIN_DRIVE_DIM + 4] += 1.1; // surprise -> wonder

    // Helper: wire residual channel (in mlpH3[0..127] via Layer 3 residual skip) AND direct semantic skip
    const linkResidual = (headIdx: number, resChan: number, weight: number) => {
      this.wHead[headIdx * BUILTIN_MLP_H3_DIM + resChan] += weight;
    };
    const linkAnchor = (headIdx: number, anchorIdx: number, weight: number) => {
      const anchor = SEMANTIC_ANCHORS[anchorIdx];
      if (!anchor) return;
      linkResidual(headIdx, anchorIdx * 2, weight);
      this.wSkip[headIdx * BUILTIN_EMBED_DIM + anchor.dimA] += weight * 0.9;
      this.wSkip[headIdx * BUILTIN_EMBED_DIM + anchor.dimB] += weight * 0.5;
    };

    // 24 Dialogue Strategy inductive priors
    // 0:warm_reciprocate, 1:shy_deflect, 2:playful_tease, 3:curious_followup, 4:gentle_comfort,
    // 5:share_observation, 6:recall_memory, 7:comment_weather, 8:react_drawing, 9:answer_feeling,
    // 10:remember_name, 11:quiet_presence, 12:greeting_soft, 13:farewell_soft, 14:apology_forgive,
    // 15:play_invite, 16:proud_boast, 17:tender_reassure, 18:nostalgic_reflect, 19:skeptical_probe,
    // 20:tsundere_deflect, 21:serene_muse, 22:starry_wonder, 23:firm_boundary
    linkAnchor(HEAD_OFFSET_STRATEGY + 12, 0, 2.3); // greeting -> greeting_soft
    linkAnchor(HEAD_OFFSET_STRATEGY + 13, 1, 2.3); // farewell -> farewell_soft
    linkAnchor(HEAD_OFFSET_STRATEGY + 0, 2, 2.1); // affection -> warm_reciprocate
    linkAnchor(HEAD_OFFSET_STRATEGY + 17, 2, 1.5); // affection -> tender_reassure
    linkAnchor(HEAD_OFFSET_STRATEGY + 1, 11, 1.5); // compliment -> shy_deflect
    linkAnchor(HEAD_OFFSET_STRATEGY + 0, 11, 1.6); // compliment -> warm_reciprocate
    linkAnchor(HEAD_OFFSET_STRATEGY + 2, 3, 2.3); // teasing -> playful_tease
    linkAnchor(HEAD_OFFSET_STRATEGY + 4, 4, 2.5); // sadness -> gentle_comfort
    linkAnchor(HEAD_OFFSET_STRATEGY + 3, 5, 2.0); // curiosity -> curious_followup
    linkAnchor(HEAD_OFFSET_STRATEGY + 5, 6, 2.1); // world_objects -> share_observation
    linkAnchor(HEAD_OFFSET_STRATEGY + 5, 17, 1.8); // music_carousel -> share_observation
    linkAnchor(HEAD_OFFSET_STRATEGY + 5, 18, 1.8); // mirror_self -> share_observation
    linkAnchor(HEAD_OFFSET_STRATEGY + 8, 7, 2.4); // drawing -> react_drawing
    linkAnchor(HEAD_OFFSET_STRATEGY + 7, 8, 2.4); // weather -> comment_weather
    linkAnchor(HEAD_OFFSET_STRATEGY + 15, 9, 2.3); // games -> play_invite
    linkAnchor(HEAD_OFFSET_STRATEGY + 6, 10, 2.1); // memory -> recall_memory
    linkResidual(HEAD_OFFSET_STRATEGY + 10, 21, 1.9); // name -> remember_name
    linkAnchor(HEAD_OFFSET_STRATEGY + 14, 12, 2.5); // apology -> apology_forgive
    linkAnchor(HEAD_OFFSET_STRATEGY + 9, 13, 2.3); // feelings -> answer_feeling
    linkAnchor(HEAD_OFFSET_STRATEGY + 23, 14, 2.7); // offense -> firm_boundary
    linkAnchor(HEAD_OFFSET_STRATEGY + 20, 14, 1.6); // offense -> tsundere_deflect
    linkAnchor(HEAD_OFFSET_STRATEGY + 16, 15, 2.5); // pride_praise -> proud_boast
    linkAnchor(HEAD_OFFSET_STRATEGY + 17, 16, 2.1); // secrets_whispers -> tender_reassure
    linkAnchor(HEAD_OFFSET_STRATEGY + 21, 19, 2.4); // cozy_rest -> serene_muse
    linkAnchor(HEAD_OFFSET_STRATEGY + 22, 20, 2.5); // wonder_stars -> starry_wonder
    linkAnchor(HEAD_OFFSET_STRATEGY + 19, 21, 2.4); // skeptic_debate -> skeptical_probe
    linkAnchor(HEAD_OFFSET_STRATEGY + 18, 22, 2.4); // nostalgia_time -> nostalgic_reflect
    linkAnchor(HEAD_OFFSET_STRATEGY + 2, 23, 1.6); // expression_cue -> playful_tease

    // Mood trajectory priors (deltaValence = HEAD_OFFSET_MOOD, deltaArousal = HEAD_OFFSET_MOOD + 1)
    linkAnchor(HEAD_OFFSET_MOOD + 0, 2, 1.25); // affection -> +valence
    linkAnchor(HEAD_OFFSET_MOOD + 0, 11, 1.05); // compliment -> +valence
    linkAnchor(HEAD_OFFSET_MOOD + 0, 15, 1.15); // pride -> +valence
    linkAnchor(HEAD_OFFSET_MOOD + 0, 19, 0.85); // cozy -> +valence
    linkAnchor(HEAD_OFFSET_MOOD + 0, 20, 1.0); // wonder -> +valence
    linkAnchor(HEAD_OFFSET_MOOD + 0, 4, -0.95); // sadness -> -valence
    linkAnchor(HEAD_OFFSET_MOOD + 0, 14, -1.45); // offense -> -valence
    linkAnchor(HEAD_OFFSET_MOOD + 1, 3, 0.95); // teasing -> +arousal
    linkAnchor(HEAD_OFFSET_MOOD + 1, 9, 1.05); // games -> +arousal
    linkAnchor(HEAD_OFFSET_MOOD + 1, 14, 1.1); // offense -> +arousal
    linkAnchor(HEAD_OFFSET_MOOD + 1, 20, 0.95); // wonder -> +arousal
    linkAnchor(HEAD_OFFSET_MOOD + 1, 1, -0.75); // farewell -> calmer
    linkAnchor(HEAD_OFFSET_MOOD + 1, 19, -0.8); // cozy_rest -> calmer

    // 12-Gate MoE Personality Priors:
    // 0:playful, 1:shy, 2:lonely, 3:mischievous, 4:dreamy, 5:quirky,
    // 6:tender, 7:proud, 8:curious, 9:stubborn, 10:awe, 11:serene
    linkAnchor(HEAD_OFFSET_MOE + 0, 9, 1.65); // games -> playful
    linkAnchor(HEAD_OFFSET_MOE + 0, 3, 1.1); // teasing -> playful
    linkResidual(HEAD_OFFSET_MOE + 0, 50, 1.2);
    linkAnchor(HEAD_OFFSET_MOE + 1, 11, 1.45); // compliment -> shy
    linkAnchor(HEAD_OFFSET_MOE + 1, 16, 1.15); // secrets -> shy
    linkAnchor(HEAD_OFFSET_MOE + 2, 4, 1.65); // sadness -> lonely
    linkAnchor(HEAD_OFFSET_MOE + 2, 22, 1.1); // nostalgia -> lonely
    linkResidual(HEAD_OFFSET_MOE + 2, 49, 1.2);
    linkAnchor(HEAD_OFFSET_MOE + 3, 3, 1.75); // teasing -> mischievous
    linkAnchor(HEAD_OFFSET_MOE + 3, 23, 1.2); // expression_cue -> mischievous
    linkAnchor(HEAD_OFFSET_MOE + 4, 8, 1.45); // weather -> dreamy
    linkAnchor(HEAD_OFFSET_MOE + 4, 17, 1.35); // music_carousel -> dreamy
    linkAnchor(HEAD_OFFSET_MOE + 5, 7, 1.35); // drawing -> quirky
    linkAnchor(HEAD_OFFSET_MOE + 5, 18, 1.35); // mirror_self -> quirky
    linkAnchor(HEAD_OFFSET_MOE + 6, 2, 1.85); // affection -> tender
    linkAnchor(HEAD_OFFSET_MOE + 6, 12, 1.25); // apology -> tender
    linkResidual(HEAD_OFFSET_MOE + 6, 48, 1.15);
    linkAnchor(HEAD_OFFSET_MOE + 7, 15, 1.95); // pride_praise -> proud
    linkAnchor(HEAD_OFFSET_MOE + 7, 11, 1.1); // compliment -> proud
    linkAnchor(HEAD_OFFSET_MOE + 8, 5, 1.75); // curiosity -> curious
    linkAnchor(HEAD_OFFSET_MOE + 8, 6, 1.25); // world_objects -> curious
    linkAnchor(HEAD_OFFSET_MOE + 8, 21, 1.3); // skeptic -> curious
    linkResidual(HEAD_OFFSET_MOE + 8, 51, 1.15);
    linkAnchor(HEAD_OFFSET_MOE + 9, 14, 2.15); // offense -> stubborn
    linkAnchor(HEAD_OFFSET_MOE + 9, 21, 1.2); // skeptic -> stubborn
    linkAnchor(HEAD_OFFSET_MOE + 10, 20, 2.0); // wonder_stars -> awe
    linkAnchor(HEAD_OFFSET_MOE + 10, 7, 1.15); // drawing -> awe
    linkAnchor(HEAD_OFFSET_MOE + 11, 19, 1.95); // cozy_rest -> serene
    linkAnchor(HEAD_OFFSET_MOE + 11, 22, 1.15); // nostalgia -> serene

    // 36 Rig Emotion inductive priors (especially wiring all 12 new emotions cleanly!)
    const rigIdx = (name: MiEmotionName) => HEAD_OFFSET_RIG + CORTEX_RIG_EMOTIONS.indexOf(name);
    linkAnchor(rigIdx('proud'), 15, 2.1);
    linkAnchor(rigIdx('affectionate'), 2, 2.0);
    linkAnchor(rigIdx('relieved'), 12, 1.8);
    linkAnchor(rigIdx('relieved'), 19, 1.4);
    linkAnchor(rigIdx('playful_cheeky'), 3, 2.0);
    linkAnchor(rigIdx('giggling'), 9, 1.7);
    linkAnchor(rigIdx('giggling'), 3, 1.5);
    linkAnchor(rigIdx('nostalgic'), 22, 2.1);
    linkAnchor(rigIdx('nostalgic'), 10, 1.4);
    linkAnchor(rigIdx('melancholy'), 4, 1.9);
    linkAnchor(rigIdx('skeptical'), 21, 2.2);
    linkAnchor(rigIdx('tsundere'), 14, 2.0);
    linkAnchor(rigIdx('sulky'), 14, 1.8);
    linkAnchor(rigIdx('vulnerable_teary'), 16, 1.7);
    linkAnchor(rigIdx('vulnerable_teary'), 2, 1.4);
    linkAnchor(rigIdx('serene'), 19, 2.1);
    linkAnchor(rigIdx('starry_eyed'), 20, 2.2);
    linkAnchor(rigIdx('awe_struck'), 20, 1.7);
    linkAnchor(rigIdx('curious'), 5, 1.8);
    linkAnchor(rigIdx('bashful_flustered'), 11, 1.6);

    // 12 Autonomous Action Policy Priors
    linkAnchor(HEAD_OFFSET_ACTION + 1, 6, 1.6); // world_objects -> inspect_landmark
    linkAnchor(HEAD_OFFSET_ACTION + 2, 8, 1.2); // weather/sky -> watch_butterfly
    linkAnchor(HEAD_OFFSET_ACTION + 3, 2, 1.6); // affection -> approach_user
    linkResidual(HEAD_OFFSET_ACTION + 3, 49, 1.2); // loneliness -> approach_user
    linkAnchor(HEAD_OFFSET_ACTION + 4, 7, 1.9); // drawing -> inspect_drawing
    linkAnchor(HEAD_OFFSET_ACTION + 5, 9, 1.9); // games -> play_ball
    linkAnchor(HEAD_OFFSET_ACTION + 6, 19, 1.6); // cozy_rest -> sit_quietly
    linkAnchor(HEAD_OFFSET_ACTION + 7, 16, 1.6); // secrets -> ambient_whisper
    linkAnchor(HEAD_OFFSET_ACTION + 8, 17, 2.2); // music_carousel -> wind_carousel
    linkAnchor(HEAD_OFFSET_ACTION + 9, 18, 2.2); // mirror_self -> peek_mirror
    linkAnchor(HEAD_OFFSET_ACTION + 10, 7, 1.7); // drawing -> sketch_doodle
    linkAnchor(HEAD_OFFSET_ACTION + 11, 4, 2.1); // sadness -> offer_comfort

    // Gentle baseline biases for Mi's dreamy/curious paper-world disposition
    this.bHead[rigIdx('curious')] += 0.35;
    this.bHead[rigIdx('cozy')] += 0.25;
    this.bHead[rigIdx('serene')] += 0.2;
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
      {
        id: 'seed_mirror',
        text: 'peeking into the tall standing mirror to check my ribbon bow and cloak',
        topic: 'tall standing mirror',
        emotionTag: 'curious',
        landmark: 'mirror',
        snippet: 'the reflection tilts its head half a beat slower than i expect',
        rewardValence: 0.5,
      },
      {
        id: 'seed_mailbox',
        text: 'checking the tiny tin mailbox for folded paper letters and quiet notes',
        topic: 'tin mailbox notes',
        emotionTag: 'nostalgic',
        landmark: 'mailbox',
        snippet: 'every folded note feels warmer than leaving the page blank',
        rewardValence: 0.58,
      },
    ];

    for (const s of seeds) {
      encodeBuiltInText256(s.text, this.scratchEmbed256);
      this.insertHopfieldVector(this.scratchEmbed256, {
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
   * Core zero-allocation forward pass:
   * 256-dim embed + 8 live drives -> 128-dim SemProj -> 256-dim GRU ->
   * 3-Layer Gated SwiGLU Residual MLP (384 -> 512 -> 512 -> 384) ->
   * 5 Heads (86 outputs: 12 MoE, 2 Mood, 36 Rig, 12 Actions, 24 Strategies) + 256-D Skip + 32-Pool Plasticity.
   */
  private forwardInternal(
    embed256: Float32Array,
    drives: Partial<CortexLiveDrives> | undefined,
    updateGru: boolean,
    gruMomentumOverride?: number,
  ): CortexForwardOutput {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.writeDrives(drives);

    // 1. Project 256-dim semantic vector + 8-dim drives -> 128-dim context vector
    const wSem = this.wSem;
    const bSem = this.bSem;
    const wDrv = this.wDrv;
    const bDrv = this.bDrv;
    const sem128 = this.sem128;
    const drv8 = this.drv8;
    for (let i = 0; i < BUILTIN_SEM_PROJ_DIM; i++) {
      let acc = bSem[i] + bDrv[i];
      const sOff = i * BUILTIN_EMBED_DIM;
      for (let j = 0; j < BUILTIN_EMBED_DIM; j += 4) {
        acc +=
          wSem[sOff + j] * embed256[j] +
          wSem[sOff + j + 1] * embed256[j + 1] +
          wSem[sOff + j + 2] * embed256[j + 2] +
          wSem[sOff + j + 3] * embed256[j + 3];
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
      sem128[i] = Math.tanh(acc);
    }

    // 2. 256-dim Deep Recurrent GRU Cell (true z_t, r_t, h~_t, h_t with gruMomentum modulation)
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

      const semFeed = BUILTIN_GRU_IN_DIM - BUILTIN_DRIVE_DIM; // 72
      for (let i = 0; i < semFeed; i++) gruIn[i] = sem128[i];
      for (let i = 0; i < BUILTIN_DRIVE_DIM; i++) gruIn[semFeed + i] = drv8[i];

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

    // 3. Assemble Input 384 = [sem128 (128), gruH (256)]
    const mlpIn384 = this.mlpIn384;
    const mlpH1 = this.mlpH1;
    const mlpH2 = this.mlpH2;
    const mlpH3 = this.mlpH3;
    for (let i = 0; i < BUILTIN_SEM_PROJ_DIM; i++) mlpIn384[i] = sem128[i];
    for (let i = 0; i < BUILTIN_GRU_DIM; i++) mlpIn384[BUILTIN_SEM_PROJ_DIM + i] = gruH[i];

    // Layer 1: Fused Gated SwiGLU 384 -> 512 + LayerNorm (4-way unrolled)
    const w1 = this.w1;
    const b1 = this.b1;
    const w1Gate = this.w1Gate;
    const b1Gate = this.b1Gate;
    for (let i = 0; i < BUILTIN_MLP_H1_DIM; i++) {
      let accV = b1[i];
      let accG = b1Gate[i];
      const off = i * BUILTIN_MLP_IN_DIM;
      for (let j = 0; j < BUILTIN_MLP_IN_DIM; j += 4) {
        const x0 = mlpIn384[j];
        const x1 = mlpIn384[j + 1];
        const x2 = mlpIn384[j + 2];
        const x3 = mlpIn384[j + 3];
        accV += w1[off + j] * x0 + w1[off + j + 1] * x1 + w1[off + j + 2] * x2 + w1[off + j + 3] * x3;
        accG +=
          w1Gate[off + j] * x0 +
          w1Gate[off + j + 1] * x1 +
          w1Gate[off + j + 2] * x2 +
          w1Gate[off + j + 3] * x3;
      }
      mlpH1[i] = accV * silu(accG);
    }
    layerNormInPlace(mlpH1, this.ln1Gamma, this.ln1Beta, BUILTIN_MLP_H1_DIM);

    // Layer 2: Fused Gated Residual SwiGLU 512 -> 512 + Residual Skip from H1 + LayerNorm
    const w2 = this.w2;
    const b2 = this.b2;
    const w2Gate = this.w2Gate;
    const b2Gate = this.b2Gate;
    for (let i = 0; i < BUILTIN_MLP_H2_DIM; i++) {
      let accV = b2[i];
      let accG = b2Gate[i];
      const off = i * BUILTIN_MLP_H1_DIM;
      for (let j = 0; j < BUILTIN_MLP_H1_DIM; j += 4) {
        const x0 = mlpH1[j];
        const x1 = mlpH1[j + 1];
        const x2 = mlpH1[j + 2];
        const x3 = mlpH1[j + 3];
        accV += w2[off + j] * x0 + w2[off + j + 1] * x1 + w2[off + j + 2] * x2 + w2[off + j + 3] * x3;
        accG +=
          w2Gate[off + j] * x0 +
          w2Gate[off + j + 1] * x1 +
          w2Gate[off + j + 2] * x2 +
          w2Gate[off + j + 3] * x3;
      }
      mlpH2[i] = accV * silu(accG) + mlpH1[i];
    }
    layerNormInPlace(mlpH2, this.ln2Gamma, this.ln2Beta, BUILTIN_MLP_H2_DIM);

    // Layer 3: Bottleneck Projection 512 -> 384 + Residual Skip from mlpIn384 + LayerNorm + GELU
    const w3 = this.w3;
    const b3 = this.b3;
    for (let i = 0; i < BUILTIN_MLP_H3_DIM; i++) {
      let acc = b3[i];
      const off = i * BUILTIN_MLP_H2_DIM;
      for (let j = 0; j < BUILTIN_MLP_H2_DIM; j += 4) {
        acc +=
          w3[off + j] * mlpH2[j] +
          w3[off + j + 1] * mlpH2[j + 1] +
          w3[off + j + 2] * mlpH2[j + 2] +
          w3[off + j + 3] * mlpH2[j + 3];
      }
      // Residual skip preserves semantic anchor + GRU fidelity cleanly
      mlpH3[i] = acc * 0.65 + mlpIn384[i];
    }
    layerNormInPlace(mlpH3, this.ln3Gamma, this.ln3Beta, BUILTIN_MLP_H3_DIM);
    for (let i = 0; i < BUILTIN_MLP_H3_DIM; i++) {
      mlpH3[i] = gelu(mlpH3[i]);
    }

    // Pool 384 -> 32 for bounded online plasticity residual adapter (12-way block average)
    const pool32 = this.pool32;
    for (let p = 0; p < BUILTIN_PLASTICITY_POOL_DIM; p++) {
      const base = p * 12;
      pool32[p] =
        (mlpH3[base] +
          mlpH3[base + 1] +
          mlpH3[base + 2] +
          mlpH3[base + 3] +
          mlpH3[base + 4] +
          mlpH3[base + 5] +
          mlpH3[base + 6] +
          mlpH3[base + 7] +
          mlpH3[base + 8] +
          mlpH3[base + 9] +
          mlpH3[base + 10] +
          mlpH3[base + 11]) *
        (1 / 12);
    }

    // 4. Multi-Head Outputs (Base Head + Direct 256-D Semantic Skip + Bounded Plasticity)
    const wHead = this.wHead;
    const bHead = this.bHead;
    const wSkip = this.wSkip;
    const deltaW = this.deltaW;
    const deltaB = this.deltaB;
    const rawHead = this.rawHead;
    for (let o = 0; o < TOTAL_HEAD_OUT; o++) {
      let acc = bHead[o] + deltaB[o];
      const hOff = o * BUILTIN_MLP_H3_DIM;
      for (let j = 0; j < BUILTIN_MLP_H3_DIM; j += 4) {
        acc +=
          wHead[hOff + j] * mlpH3[j] +
          wHead[hOff + j + 1] * mlpH3[j + 1] +
          wHead[hOff + j + 2] * mlpH3[j + 2] +
          wHead[hOff + j + 3] * mlpH3[j + 3];
      }
      const skOff = o * BUILTIN_EMBED_DIM;
      for (let j = 0; j < BUILTIN_EMBED_DIM; j += 4) {
        acc +=
          wSkip[skOff + j] * embed256[j] +
          wSkip[skOff + j + 1] * embed256[j + 1] +
          wSkip[skOff + j + 2] * embed256[j + 2] +
          wSkip[skOff + j + 3] * embed256[j + 3];
      }
      const pOff = o * BUILTIN_PLASTICITY_POOL_DIM;
      for (let j = 0; j < BUILTIN_PLASTICITY_POOL_DIM; j += 4) {
        acc +=
          deltaW[pOff + j] * pool32[j] +
          deltaW[pOff + j + 1] * pool32[j + 1] +
          deltaW[pOff + j + 2] * pool32[j + 2] +
          deltaW[pOff + j + 3] * pool32[j + 3];
      }
      rawHead[o] = acc;
    }

    // Decode all 5 heads
    softmaxSlice(this.rawHead, HEAD_OFFSET_MOE, CORTEX_MOE_TRAITS.length, this.outMoe, 0.92);
    const deltaValence = Math.tanh(this.rawHead[HEAD_OFFSET_MOOD] * 0.42) * 0.35;
    const deltaArousal = Math.tanh(this.rawHead[HEAD_OFFSET_MOOD + 1] * 0.42) * 0.35;
    const bestRigIdx = softmaxSlice(
      this.rawHead,
      HEAD_OFFSET_RIG,
      CORTEX_RIG_EMOTIONS.length,
      this.outRig,
      0.85,
    );
    const bestActionIdx = softmaxSlice(
      this.rawHead,
      HEAD_OFFSET_ACTION,
      CORTEX_ACTION_POLICIES.length,
      this.outAction,
      0.9,
    );
    const bestStrategyIdx = softmaxSlice(
      this.rawHead,
      HEAD_OFFSET_STRATEGY,
      CORTEX_DIALOGUE_STRATEGIES.length,
      this.outStrategy,
      0.78,
    );

    const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.lastForwardMs = Number(Math.max(0.02, t1 - t0).toFixed(2));
    this.lastDeltaValence = deltaValence;
    this.lastDeltaArousal = deltaArousal;
    this.lastTopRig = CORTEX_RIG_EMOTIONS[bestRigIdx];
    this.lastTopAction = CORTEX_ACTION_POLICIES[bestActionIdx];
    this.lastTopStrategy = CORTEX_DIALOGUE_STRATEGIES[bestStrategyIdx];

    // Refresh combined 64-bin spectrum (256-dim encoder 4-way pooled + 256-dim GRU 4-way pooled)
    for (let i = 0; i < 64; i++) {
      const b = i * 4;
      const encAvg =
        (Math.abs(embed256[b]) +
          Math.abs(embed256[b + 1]) +
          Math.abs(embed256[b + 2]) +
          Math.abs(embed256[b + 3])) *
        1.15;
      const gruAvg =
        (Math.abs(this.gruH[b]) +
          Math.abs(this.gruH[b + 1]) +
          Math.abs(this.gruH[b + 2]) +
          Math.abs(this.gruH[b + 3])) *
        0.36;
      this.spectrum64[i] = clamp(encAvg + gruAvg, 0.03, 1.0);
    }

    return {
      moeWeights: this.buildMoeWeightsRecord(false),
      deltaValence,
      deltaArousal,
      topRigEmotion: this.lastTopRig,
      rigScores: this.outRig,
      topActionPolicy: this.lastTopAction,
      actionScores: this.outAction,
      topStrategy: this.lastTopStrategy,
      strategyScores: this.outStrategy,
      gruNorm: this.lastGruNorm,
      forwardMs: this.lastForwardMs,
    };
  }

  private buildMoeWeightsRecord(rounded: boolean): Record<CortexMoeTrait, number> {
    const out = {} as Record<CortexMoeTrait, number>;
    for (let i = 0; i < CORTEX_MOE_TRAITS.length; i++) {
      const val = this.outMoe[i];
      out[CORTEX_MOE_TRAITS[i]] = rounded ? Number(val.toFixed(3)) : val;
    }
    return out;
  }

  /**
   * High-frequency zero-GC ambient step called from Mi's reflex loop (~2Hz).
   * Gently nudges GRU and produces live mood/MoE/action biases; emits UI snapshot at most
   * once per 1.2s ONLY while Observatory or Settings is subscribed.
   */
  public stepAmbient(drives: Partial<CortexLiveDrives>, updateGru = false): CortexForwardOutput {
    const out = this.forwardInternal(this.lastEmbed256, drives, updateGru);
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
   * Updates the 256-dim encoder, steps the 256-dim GRU, runs the 3-Layer Gated SwiGLU MLP,
   * and retrieves top Hopfield associative memories.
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
    embedding256: Float32Array;
    hopfieldHits: HopfieldRetrievalHit[];
  } {
    encodeBuiltInText256(params.text, this.lastEmbed256);
    if (params.slot2Embedding && params.slot2Embedding.length >= 32) {
      fuseSlot2IntoBuiltIn256(this.lastEmbed256, params.slot2Embedding, 0.35);
    }

    const output = this.forwardInternal(this.lastEmbed256, params.drives, true);
    const beta = miConfigRef.current.brain.builtInHopfieldBeta ?? 8.0;
    const hopfieldHits = this.retrieveHopfield(
      this.lastEmbed256,
      beta,
      params.hopfieldTopK ?? 4,
    );

    if (params.storeInHopfield && params.hopfieldMeta) {
      this.insertHopfieldVector(this.lastEmbed256, {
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
    return {
      output,
      embedding128: this.lastEmbed256,
      embedding256: this.lastEmbed256,
      hopfieldHits,
    };
  }

  /**
   * Stores an episodic memory key (256-dim normalized) into the 512-slot Modern Hopfield Memory bank.
   * Deduplicates near-identical memories (cosine > 0.94) by refreshing metadata & blending key.
   */
  public storeHopfieldMemory(
    text: string,
    meta: Omit<HopfieldMemoryMeta, 'id' | 'ts'> & { id?: string; ts?: number },
    slot2Embedding?: Float32Array | number[] | null,
  ): void {
    encodeBuiltInText256(text, this.scratchEmbed256);
    if (slot2Embedding && slot2Embedding.length >= 32) {
      fuseSlot2IntoBuiltIn256(this.scratchEmbed256, slot2Embedding, 0.35);
    }
    this.insertHopfieldVector(this.scratchEmbed256, {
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

  private insertHopfieldVector(vec256: Float32Array, meta: HopfieldMemoryMeta): void {
    const count = this.hopfieldMeta.length;
    let dupIdx = -1;
    for (let i = 0; i < count; i++) {
      const off = i * BUILTIN_EMBED_DIM;
      let dot = 0;
      for (let d = 0; d < BUILTIN_EMBED_DIM; d++) {
        dot += this.hopfieldKeys[off + d] * vec256[d];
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
      this.hopfieldKeys[off + d] = vec256[d];
    }
  }

  /**
   * Continuous Modern Hopfield Attention Retrieval: softmax(beta * K * q).
   * Runs directly over flat Float32Array(512 * 256).
   */
  public retrieveHopfield(
    query256: Float32Array,
    betaOverride?: number,
    topK = 4,
  ): HopfieldRetrievalHit[] {
    const count = this.hopfieldMeta.length;
    if (count === 0) return [];
    const beta = clamp(betaOverride ?? miConfigRef.current.brain.builtInHopfieldBeta ?? 8.0, 1.0, 24.0);
    const qLen = Math.min(query256.length, BUILTIN_EMBED_DIM);

    let maxScaled = -Infinity;
    for (let i = 0; i < count; i++) {
      const off = i * BUILTIN_EMBED_DIM;
      let dot = 0;
      for (let d = 0; d < qLen; d++) {
        dot += this.hopfieldKeys[off + d] * query256[d];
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
        const next = this.deltaW[wOff + j] + step * this.pool32[j];
        this.deltaW[wOff + j] = clamp(next, -BUILTIN_PLASTICITY_CLAMP, BUILTIN_PLASTICITY_CLAMP);
      }
      this.deltaB[outIdx] = clamp(
        this.deltaB[outIdx] + step * 0.35,
        -BUILTIN_PLASTICITY_CLAMP,
        BUILTIN_PLASTICITY_CLAMP,
      );
    };

    nudgeOutput(HEAD_OFFSET_MOOD, 0.85);
    if (Math.abs(reward) > 0.45) {
      nudgeOutput(HEAD_OFFSET_MOOD + 1, reward > 0 ? 0.35 : -0.4);
    }

    if (params.traitHint) {
      const idx = CORTEX_MOE_TRAITS.indexOf(params.traitHint);
      if (idx >= 0) nudgeOutput(HEAD_OFFSET_MOE + idx, 1.0);
    } else {
      let bestTrait = 0;
      for (let i = 1; i < this.outMoe.length; i++) {
        if (this.outMoe[i] > this.outMoe[bestTrait]) bestTrait = i;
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
    this.forwardInternal(this.lastEmbed256, DEFAULT_DRIVES, false);
    this.schedulePersist();
    this.emitSnapshot();
  }

  /**
   * Returns a read-only view of the live 64-bin combined spectrum
   * (256-dim encoder + 256-dim GRU activations) for the Observatory oscilloscope.
   */
  public getLiveSpectrum64(): Float32Array {
    return this.spectrum64;
  }

  public getLastEmbedding256(): Float32Array {
    return this.lastEmbed256;
  }

  /** Backwards-compatible accessor returning the live semantic embedding vector. */
  public getLastEmbedding128(): Float32Array {
    return this.lastEmbed256;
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
      moeWeights: this.buildMoeWeightsRecord(true),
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
      const quantized = new Int8Array(count * BUILTIN_EMBED_DIM);
      for (let i = 0; i < count * BUILTIN_EMBED_DIM; i++) {
        quantized[i] = Math.round(clamp(this.hopfieldKeys[i], -1, 1) * 127);
      }
      const payload: PersistedCortexPayload = {
        v: 2,
        plasticityUpdates: this.plasticityUpdates,
        lastPlasticityReason: this.lastPlasticityReason,
        gruH: Array.from(this.gruH, (v) => Number(v.toFixed(4))),
        deltaW: Array.from(this.deltaW, (v) => Number(v.toFixed(4))),
        deltaB: Array.from(this.deltaB, (v) => Number(v.toFixed(4))),
        hopfieldMeta: this.hopfieldMeta,
        hopfieldKeysB64: int8ToBase64(quantized),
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
      if (parsed.v !== 2) return;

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
        typeof parsed.hopfieldKeysB64 === 'string' &&
        parsed.hopfieldMeta.length > 0
      ) {
        const cap = Math.min(parsed.hopfieldMeta.length, BUILTIN_HOPFIELD_CAP);
        const decoded = base64ToInt8(parsed.hopfieldKeysB64, parsed.hopfieldMeta.length * BUILTIN_EMBED_DIM);
        if (decoded) {
          this.hopfieldMeta = parsed.hopfieldMeta.slice(0, cap);
          for (let i = 0; i < cap * BUILTIN_EMBED_DIM; i++) {
            this.hopfieldKeys[i] = clamp(decoded[i] / 127, -1, 1);
          }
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
  if (paramCount >= 1_000_000) {
    return `${(paramCount / 1_000_000).toFixed(2)}M params`;
  }
  return `${Math.round(paramCount / 1000)}K params`;
}
