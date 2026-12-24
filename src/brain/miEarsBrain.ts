/**
 * Living Neural Ears — Trainable Intent & Sentiment Brain (Pure TypeScript Float32Array)
 * --------------------------------------------------------------------------------------
 * Architecture (~26,784 trainable Float32Array parameters):
 *  - Input: 384-dim L2-normalized sentence embedding (from ONNX MiniLM-L6-v2 or instant TS fallback)
 *  - Trainable MLP Adapter: Dense(384 -> 64) + tanh -> Dense(64 -> 30 intents)
 *  - Fused with Cosine-Similarity Anchor Prototypes (curated multi-phrase bank + user-taught slang!)
 *  - 6-Cluster Emotional Sentiment Bridge feeding smooth 4D Affect & RL reward deltas into MoE
 *  - Instant online SGD learning via teachPhrase() + Neural Lab layer editing, freezing & undo.
 */

import { computeFallbackTextEmbedding, EARS_EMBED_DIM } from './onnxSenses';

export const EARS_HIDDEN_DIM = 64;

export const EARS_INTENTS = [
  'landmark_lamp',
  'landmark_tree',
  'landmark_puddle',
  'landmark_sprout',
  'landmark_books',
  'landmark_sun',
  'landmark_mailbox',
  'atmosphere_morning',
  'atmosphere_golden',
  'atmosphere_twilight',
  'weather_breeze',
  'weather_petals',
  'weather_drizzle',
  'appearance_hat_toggle',
  'appearance_style_change',
  'toy_music_box',
  'toy_ball',
  'toy_dice',
  'toy_other',
  'walk_bench',
  'walk_easel',
  'walk_floor',
  'walk_center',
  'canvas_stamp_grid',
  'canvas_clear',
  'write_mailbox_note',
  'emote_greet',
  'emote_playful',
  'sketch_doodle',
  'play_tictactoe',
  'open_conversation',
] as const;

export type EarsIntentId = (typeof EARS_INTENTS)[number];
export const EARS_INTENT_COUNT = EARS_INTENTS.length; // 31

export const EARS_INTENT_LABELS: Record<EarsIntentId, string> = {
  landmark_lamp: 'toggle streetlamp',
  landmark_tree: 'ring wind chimes',
  landmark_puddle: 'splash paper boat',
  landmark_sprout: 'water sprout',
  landmark_books: 'flip storybooks',
  landmark_sun: 'wave at sun/sky',
  landmark_mailbox: 'check mailbox',
  atmosphere_morning: 'morning paper sky',
  atmosphere_golden: 'golden hour sky',
  atmosphere_twilight: 'twilight sky',
  weather_breeze: 'gentle breeze',
  weather_petals: 'drifting petals',
  weather_drizzle: 'soft drizzle',
  appearance_hat_toggle: 'beret on / off',
  appearance_style_change: 'change hair / cloak',
  toy_music_box: 'play music box',
  toy_ball: 'play with ball',
  toy_dice: 'roll dice',
  toy_other: 'bring out a toy',
  walk_bench: 'sit on bench',
  walk_easel: 'go to easel',
  walk_floor: 'go to floor paper',
  walk_center: 'come to center',
  canvas_stamp_grid: 'stamp 3x3 grid',
  canvas_clear: 'clear paper',
  write_mailbox_note: 'write mailbox note',
  emote_greet: 'wave / say hi',
  emote_playful: 'hop / spin / dance',
  sketch_doodle: 'sketch a doodle',
  play_tictactoe: 'play tic-tac-toe',
  open_conversation: 'chat with Cloud Gemini',
};

export type SentimentClusterId =
  | 'praise'
  | 'comfort'
  | 'playful'
  | 'scold'
  | 'sad'
  | 'farewell';

export interface EarsSentimentPulse {
  dominantSentiment: SentimentClusterId | 'neutral';
  strength: number; // 0..1
  valenceDelta: number;
  arousalDelta: number;
  trustDelta: number;
  mischiefDelta: number;
  rewardDelta: number;
  isRuleScold: boolean;
}

export interface EarsRouteResult {
  intent: EarsIntentId;
  confidence: number; // 0..1 calibrated
  rawScore: number;
  margin: number; // best rawScore minus second-best rawScore
  runnerUpIntent: EarsIntentId;
  runnerUpConfidence: number;
  matchedTaughtPhrase: string | null;
  sentiment: EarsSentimentPulse;
}

export const STRICT_OFFLINE_INTENT_MIN_CONFIDENCE = 0.76;
export const STRICT_OFFLINE_INTENT_MIN_MARGIN = 0.08;

/**
 * Explicit farewell phrase guard: offline farewell must NEVER trigger from loose
 * embedding cosine similarity alone (e.g. "hi mi!" or "do you like night or day").
 */
export function isExplicitFarewell(text: string): boolean {
  return /\b(bye|goodbye|see ya|see you|goodnight|good night|gotta go|have to go|leaving now|talk later)\b/i.test(
    text.trim(),
  );
}

/**
 * Explicit greeting phrase guard checked BEFORE general semantic intents when offline.
 */
export function isExplicitGreeting(text: string): boolean {
  return /\b(hi|hello|hey|yo|good morning|good evening)\b/i.test(text.trim());
}

/**
 * Strict gate for embedding-based offline intent matching: requires BOTH high confidence
 * (>= 0.76) AND a clear margin (>= 0.08) over the second-best intent, unless explicitly taught.
 */
export function passesStrictOfflineIntentGate(
  route: Pick<EarsRouteResult, 'intent' | 'confidence' | 'margin' | 'matchedTaughtPhrase'>,
  minConfidence = STRICT_OFFLINE_INTENT_MIN_CONFIDENCE,
  minMargin = STRICT_OFFLINE_INTENT_MIN_MARGIN,
): boolean {
  if (route.intent === 'open_conversation') return false;
  if (route.matchedTaughtPhrase) return true;
  return route.confidence >= minConfidence && route.margin >= minMargin;
}

export interface LearnedSlangPrototype {
  id: string;
  phrase: string;
  intent: EarsIntentId;
  embedding: number[]; // 384 floats
  backend: 'onnx' | 'fallback';
  createdAt: number;
}

export interface SerializedEarsBrain {
  version: 1;
  w1: number[];
  b1: number[];
  w2: number[];
  b2: number[];
  frozenLayers: string[];
  learningUpdates: number;
  taughtPrototypes: LearnedSlangPrototype[];
}

// Curated multi-phrase semantic anchors covering direct & indirect phrasing
const INTENT_ANCHOR_PHRASES: Record<EarsIntentId, string[]> = {
  landmark_lamp: [
    'turn on the streetlamp',
    'toggle the lamp',
    'it is getting kind of dim in here',
    'its getting dark in here',
    'too dark can you light the lantern',
    'turn off the light please',
    'make it brighter over there',
  ],
  landmark_tree: [
    'ring the wind chimes',
    'tap the tree chimes',
    'shake the sakura tree',
    'make the wind chimes play a tune',
    'go listen to the chimes on the tree',
  ],
  landmark_puddle: [
    'splash the paper boat',
    'sail the little boat in the puddle',
    'play by the water puddle',
    'nudge the origami boat',
  ],
  landmark_sprout: [
    'water the little sprout',
    'help the plant grow',
    'take care of the flower pot',
    'water the seedling so it blooms',
  ],
  landmark_books: [
    'flip through the storybooks',
    'read a notebook page',
    'look at the stack of books',
    'open the sketchbook pile',
  ],
  landmark_sun: [
    'wave at the sun',
    'say hello to the sky',
    'look up at the sun and clouds',
  ],
  landmark_mailbox: [
    'check the mailbox',
    'see if there is any mail',
    'open the postbox for letters',
  ],
  atmosphere_morning: [
    'switch to morning sky',
    'make it morning paper daylight',
    'change time to sunrise dawn',
  ],
  atmosphere_golden: [
    'make it golden hour',
    'change sky to warm sunset afternoon',
    'amber golden light please',
  ],
  atmosphere_twilight: [
    'make it twilight night sky',
    'turn the sky to dusk evening',
    'starry night time please',
  ],
  weather_breeze: [
    'set weather to gentle breeze',
    'clear sky with soft wind',
    'stop the rain make it breezy',
  ],
  weather_petals: [
    'make petals drift down',
    'falling blossom petals weather',
    'turn on floating pink petals',
  ],
  weather_drizzle: [
    'make it drizzle softly',
    'turn on gentle rain drops',
    'rainy cozy weather please',
  ],
  appearance_hat_toggle: [
    'take off your beret',
    'put your hat back on',
    'toggle your beret please',
    'wear your little cap',
  ],
  appearance_style_change: [
    'change your cloak color to terracotta',
    'switch your hair color to honey or midnight',
    'wear the sage or cobalt outfit',
    'try a new cloak style',
  ],
  toy_music_box: [
    'wind up the music box',
    'play the music box melody',
    'bring out a music box',
  ],
  toy_ball: [
    'kick the ball around',
    'bring out the bouncy ball',
    'play catch with the ball',
  ],
  toy_dice: [
    'roll the dice',
    'throw a die for luck',
    'bring out the dice toy',
  ],
  toy_other: [
    'bring out a pinwheel or paper plane',
    'blow some bubbles with the bubble wand',
    'play the ukulele or teacup',
    'spawn a fun toy for us',
  ],
  walk_bench: [
    'go sit on the bench',
    'rest on the wooden bench',
    'take a little seat and relax',
  ],
  walk_easel: [
    'walk over to the easel',
    'stand by the painting easel',
    'go look at the easel canvas',
  ],
  walk_floor: [
    'walk to the floor paper',
    'come to the big sketchbook on the ground',
    'step onto the floor canvas',
  ],
  walk_center: [
    'come here to the center',
    'walk back to the middle',
    'come closer to me',
  ],
  canvas_stamp_grid: [
    'stamp a 3x3 grid on the floor',
    'draw a tic tac toe board grid',
    'put a blank template on the canvas',
  ],
  canvas_clear: [
    'clear the canvas paper',
    'erase the floor drawing',
    'wipe the easel clean',
  ],
  write_mailbox_note: [
    'leave a note in the mailbox saying hello',
    'write a little letter in the postbox',
    'slip a secret note into the mailbox',
  ],
  emote_greet: [
    'hi mi hello there',
    'hey little buddy wave hello',
    'good morning mi',
  ],
  emote_playful: [
    'do a little spin',
    'jump and hop around',
    'do a happy wiggle dance',
  ],
  sketch_doodle: [
    'draw a star for me',
    'sketch a little cat on the floor',
    'doodle a flower or heart',
    'draw something cute on the easel',
    'can you sketch a sun or house',
    'draw a tiny boat or cloud',
  ],
  play_tictactoe: [
    'lets play tic tac toe',
    'play noughts and crosses with me',
    'your move on the tic tac toe grid',
    'play xo game on the floor',
  ],
  open_conversation: [
    'tell me a story about why the sky is made of paper',
    'what do you think about dreams and memories',
    'how are you feeling today and what did you learn',
    'can you explain how stars work',
    'make me a custom paper standee gift of a tiny dragon',
    'remember that my favorite color is emerald green',
    'who are you and what is your favorite memory with me',
    'why do people get lonely sometimes',
  ],
};

const SENTIMENT_ANCHOR_PHRASES: Record<SentimentClusterId, string[]> = {
  praise: [
    'good girl you are so cute and sweet',
    'i love you mi thank you so much',
    'amazing job im so proud of you',
    'you are the best little artist',
  ],
  comfort: [
    'its okay dont worry im right here with you',
    'gentle pats take your time you are safe',
    'everything will be alright warm hug',
  ],
  playful: [
    'haha youre so silly and cheeky',
    'hehe boop little gremlin lets play',
    'lol thats funny you goofy buddy',
  ],
  scold: [
    'stop doing that dont cheat play fair',
    'hey no cheating follow the rules',
    'bad mi stop being annoying be quiet',
    'that was rude please listen to the rules',
  ],
  sad: [
    'im feeling kind of sad and lonely today',
    'i missed you i feel so tired and down',
    'sigh today was really rough and lonely',
  ],
  farewell: [
    'goodbye mi see you later',
    'goodnight sleep well ill be back soon',
    'im leaving for a bit bye bye',
  ],
};

function dot384(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < EARS_EMBED_DIM; i++) s += a[i] * b[i];
  return s;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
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

export class MiEarsBrain {
  // Trainable MLP adapter: 384 -> 64 -> 31 (~26,655 weights + biases)
  public w1 = new Float32Array(EARS_HIDDEN_DIM * EARS_EMBED_DIM); // 24,576
  public b1 = new Float32Array(EARS_HIDDEN_DIM); // 64
  public w2 = new Float32Array(EARS_INTENT_COUNT * EARS_HIDDEN_DIM); // 1,984
  public b2 = new Float32Array(EARS_INTENT_COUNT); // 31

  public frozenLayers = new Set<string>();
  public learningUpdates = 0;
  public taughtPrototypes: LearnedSlangPrototype[] = [];

  private anchorEmbeddings: Record<EarsIntentId, Float32Array[]>;
  private sentimentEmbeddings: Record<SentimentClusterId, Float32Array[]>;
  private hiddenBuf = new Float32Array(EARS_HIDDEN_DIM);
  private logitsBuf = new Float32Array(EARS_INTENT_COUNT);
  private probsBuf = new Float32Array(EARS_INTENT_COUNT);
  private anchorsBackend: 'onnx' | 'fallback' = 'fallback';

  // 5-step Undo ring buffer for Neural Lab edits
  private undoStack: Array<{ w1: Float32Array; b1: Float32Array; w2: Float32Array; b2: Float32Array }> = [];

  constructor(seed = 42107) {
    this.anchorEmbeddings = this.buildFallbackIntentAnchors();
    this.sentimentEmbeddings = this.buildFallbackSentimentAnchors();
    this.initWeights(seed);
    this.bootstrapFromAnchors(4);
  }

  public getParamCount(): number {
    return this.w1.length + this.b1.length + this.w2.length + this.b2.length;
  }

  public getAnchorsBackend(): 'onnx' | 'fallback' {
    return this.anchorsBackend;
  }

  private buildFallbackIntentAnchors(): Record<EarsIntentId, Float32Array[]> {
    const out = {} as Record<EarsIntentId, Float32Array[]>;
    for (const id of EARS_INTENTS) {
      out[id] = INTENT_ANCHOR_PHRASES[id].map((p) => computeFallbackTextEmbedding(p));
    }
    return out;
  }

  private buildFallbackSentimentAnchors(): Record<SentimentClusterId, Float32Array[]> {
    const out = {} as Record<SentimentClusterId, Float32Array[]>;
    for (const key of Object.keys(SENTIMENT_ANCHOR_PHRASES) as SentimentClusterId[]) {
      out[key] = SENTIMENT_ANCHOR_PHRASES[key].map((p) => computeFallbackTextEmbedding(p));
    }
    return out;
  }

  public initWeights(seed = 42107): void {
    const rng = createMulberry32(seed);
    const s1 = Math.sqrt(2 / (EARS_EMBED_DIM + EARS_HIDDEN_DIM));
    for (let i = 0; i < this.w1.length; i++) {
      this.w1[i] = (rng() * 2 - 1) * s1;
    }
    this.b1.fill(0);
    const s2 = Math.sqrt(2 / (EARS_HIDDEN_DIM + EARS_INTENT_COUNT));
    for (let i = 0; i < this.w2.length; i++) {
      this.w2[i] = (rng() * 2 - 1) * s2;
    }
    this.b2.fill(0);
    this.learningUpdates = 0;
  }

  /** Fast deterministic pre-training on all anchor embeddings (~15ms) */
  public bootstrapFromAnchors(epochs = 4, lr = 0.08): void {
    for (let ep = 0; ep < epochs; ep++) {
      for (let intentIdx = 0; intentIdx < EARS_INTENT_COUNT; intentIdx++) {
        const intentId = EARS_INTENTS[intentIdx];
        const vecs = this.anchorEmbeddings[intentId];
        for (let k = 0; k < vecs.length; k++) {
          this.trainStepInternal(vecs[k], intentIdx, lr, false);
        }
      }
      for (const taught of this.taughtPrototypes) {
        const idx = EARS_INTENTS.indexOf(taught.intent);
        if (idx >= 0 && taught.embedding.length === EARS_EMBED_DIM) {
          this.trainStepInternal(Float32Array.from(taught.embedding), idx, lr * 1.4, false);
        }
      }
    }
  }

  /**
   * Re-embeds all curated intent & sentiment anchors when ONNX MiniLM-L6-v2 finishes loading,
   * and gently adapts the trainable head to the ONNX semantic embedding space.
   */
  public async refreshAnchorsWithEncoder(
    encodeFn: (text: string) => Promise<Float32Array>,
  ): Promise<void> {
    const nextIntents = {} as Record<EarsIntentId, Float32Array[]>;
    for (const id of EARS_INTENTS) {
      const phrases = INTENT_ANCHOR_PHRASES[id];
      const vecs: Float32Array[] = [];
      for (const p of phrases) {
        vecs.push(await encodeFn(p));
      }
      nextIntents[id] = vecs;
    }

    const nextSent = {} as Record<SentimentClusterId, Float32Array[]>;
    for (const key of Object.keys(SENTIMENT_ANCHOR_PHRASES) as SentimentClusterId[]) {
      const vecs: Float32Array[] = [];
      for (const p of SENTIMENT_ANCHOR_PHRASES[key]) {
        vecs.push(await encodeFn(p));
      }
      nextSent[key] = vecs;
    }

    // Also re-embed any previously taught user slang phrases into ONNX space!
    for (const taught of this.taughtPrototypes) {
      const v = await encodeFn(taught.phrase);
      taught.embedding = Array.from(v);
      taught.backend = 'onnx';
    }

    this.anchorEmbeddings = nextIntents;
    this.sentimentEmbeddings = nextSent;
    this.anchorsBackend = 'onnx';
    this.bootstrapFromAnchors(5, 0.09);
  }

  private forwardMlp(embedding: Float32Array): Float32Array {
    for (let h = 0; h < EARS_HIDDEN_DIM; h++) {
      let sum = this.b1[h];
      const off = h * EARS_EMBED_DIM;
      for (let i = 0; i < EARS_EMBED_DIM; i++) {
        sum += this.w1[off + i] * embedding[i];
      }
      this.hiddenBuf[h] = Math.tanh(sum);
    }

    let maxLogit = -Infinity;
    for (let o = 0; o < EARS_INTENT_COUNT; o++) {
      let sum = this.b2[o];
      const off = o * EARS_HIDDEN_DIM;
      for (let h = 0; h < EARS_HIDDEN_DIM; h++) {
        sum += this.w2[off + h] * this.hiddenBuf[h];
      }
      this.logitsBuf[o] = sum;
      if (sum > maxLogit) maxLogit = sum;
    }

    let expSum = 0;
    for (let o = 0; o < EARS_INTENT_COUNT; o++) {
      const e = Math.exp(clamp(this.logitsBuf[o] - maxLogit, -20, 20));
      this.probsBuf[o] = e;
      expSum += e;
    }
    const inv = expSum > 1e-12 ? 1 / expSum : 1 / EARS_INTENT_COUNT;
    for (let o = 0; o < EARS_INTENT_COUNT; o++) {
      this.probsBuf[o] *= inv;
    }
    return this.probsBuf;
  }

  private trainStepInternal(
    embedding: Float32Array,
    targetIdx: number,
    lr: number,
    countUpdate: boolean,
  ): void {
    const probs = this.forwardMlp(embedding);
    const dLogits = new Float32Array(EARS_INTENT_COUNT);
    for (let o = 0; o < EARS_INTENT_COUNT; o++) {
      dLogits[o] = probs[o] - (o === targetIdx ? 1 : 0);
    }

    const dHidden = new Float32Array(EARS_HIDDEN_DIM);
    const freezeW2 = this.frozenLayers.has('ears_w2');
    for (let o = 0; o < EARS_INTENT_COUNT; o++) {
      const g = dLogits[o];
      const off = o * EARS_HIDDEN_DIM;
      for (let h = 0; h < EARS_HIDDEN_DIM; h++) {
        dHidden[h] += this.w2[off + h] * g;
        if (!freezeW2) {
          this.w2[off + h] = clamp(this.w2[off + h] - lr * g * this.hiddenBuf[h], -5, 5);
        }
      }
      if (!freezeW2) {
        this.b2[o] = clamp(this.b2[o] - lr * g * 0.5, -5, 5);
      }
    }

    if (!this.frozenLayers.has('ears_w1')) {
      for (let h = 0; h < EARS_HIDDEN_DIM; h++) {
        const dt = dHidden[h] * (1 - this.hiddenBuf[h] * this.hiddenBuf[h]);
        if (Math.abs(dt) < 1e-7) continue;
        const off = h * EARS_EMBED_DIM;
        for (let i = 0; i < EARS_EMBED_DIM; i++) {
          const inp = embedding[i];
          if (inp !== 0) {
            this.w1[off + i] = clamp(this.w1[off + i] - lr * dt * inp, -5, 5);
          }
        }
        this.b1[h] = clamp(this.b1[h] - lr * dt * 0.5, -5, 5);
      }
    }

    if (countUpdate) {
      this.learningUpdates += 1;
    }
  }

  /**
   * Analyze affective sentiment of any user-typed sentence to immediately
   * feed smooth emotion & RL deltas into Mi's Embodied MoE Brain.
   */
  public analyzeSentiment(text: string, embedding: Float32Array): EarsSentimentPulse {
    const scores: Record<SentimentClusterId, number> = {
      praise: 0,
      comfort: 0,
      playful: 0,
      scold: 0,
      sad: 0,
      farewell: 0,
    };

    for (const key of Object.keys(scores) as SentimentClusterId[]) {
      let best = -1;
      for (const anchor of this.sentimentEmbeddings[key]) {
        const sim = dot384(embedding, anchor);
        if (sim > best) best = sim;
      }
      scores[key] = Math.max(0, best);
    }

    const lower = text.toLowerCase();
    const isRuleScold = /\b(cheat|cheated|cheating|follow the rules|play fair|outside the box|stay inside)\b/i.test(
      lower,
    );
    if (isRuleScold) {
      scores.scold = Math.max(scores.scold, 0.72);
    }

    // Strictly guard praise, comfort, and farewell so ordinary chat ("hi mi!", "do you like night or day")
    // NEVER falsely triggers blush or offline farewell from loose cosine similarity!
    const hasExplicitPraise =
      /\b(love you|i love|good girl|so cute|adorable|sweetheart|so sweet|thank you|thanks|proud of you|amazing job|wonderful|youre the best|you're the best|best artist|great job|nice job|pretty|clever girl)\b/i.test(
        lower,
      );
    const hasExplicitComfort =
      /\b(its okay|it's okay|don't worry|dont worry|you are safe|gentle pat|warm hug|hug you|i'm here for you|im here for you)\b/i.test(
        lower,
      );
    const hasExplicitFarewell = isExplicitFarewell(lower);
    const hasExplicitScold =
      isRuleScold ||
      /\b(stop it|bad mi|bad yumi|bad girl|shut up|stupid|dumb|idiot|annoying|mean|rude|hate you|you suck|go away|leave me alone|don'?t do that|why did you do that|you broke|knock it off|be quiet|ugh stop)\b/i.test(
        lower,
      );
    const hasExplicitSad =
      /\b(i'?m sad|feel sad|so sad|lonely|crying|cry|hurt me|miss you|depressed|upset|heartbroken|sorry|bad day|tired of)\b/i.test(
        lower,
      );
    if (!hasExplicitPraise && scores.praise < 0.58) {
      scores.praise *= 0.32;
    }
    if (!hasExplicitComfort && scores.comfort < 0.58) {
      scores.comfort *= 0.32;
    }
    if (!hasExplicitScold && scores.scold < 0.72) {
      scores.scold *= 0.25;
    }
    if (!hasExplicitSad && scores.sad < 0.72) {
      scores.sad *= 0.3;
    }
    if (hasExplicitFarewell) {
      scores.farewell = Math.max(scores.farewell, 0.78);
    } else {
      scores.farewell = 0;
    }

    let bestCluster: SentimentClusterId | 'neutral' = 'neutral';
    let bestScore = 0.34;
    for (const key of Object.keys(scores) as SentimentClusterId[]) {
      if (scores[key] > bestScore) {
        bestScore = scores[key];
        bestCluster = key;
      }
    }

    const strength = bestCluster === 'neutral' ? 0 : clamp((bestScore - 0.24) / 0.62, 0, 1);
    let valenceDelta = 0;
    let arousalDelta = 0;
    let trustDelta = 0;
    let mischiefDelta = 0;
    let rewardDelta = 0;

    switch (bestCluster) {
      case 'praise':
        valenceDelta = 0.24 * strength;
        arousalDelta = 0.14 * strength;
        trustDelta = 0.12 * strength;
        rewardDelta = 0.45 * strength;
        break;
      case 'comfort':
        valenceDelta = 0.18 * strength;
        arousalDelta = -0.10 * strength;
        trustDelta = 0.14 * strength;
        rewardDelta = 0.35 * strength;
        break;
      case 'playful':
        valenceDelta = 0.16 * strength;
        arousalDelta = 0.22 * strength;
        mischiefDelta = 0.18 * strength;
        rewardDelta = 0.30 * strength;
        break;
      case 'scold':
        valenceDelta = -0.22 * strength;
        arousalDelta = 0.10 * strength;
        trustDelta = -0.05 * strength;
        mischiefDelta = -0.22 * strength;
        rewardDelta = -0.45 * strength;
        break;
      case 'sad':
        valenceDelta = -0.14 * strength;
        arousalDelta = -0.12 * strength;
        trustDelta = 0.06 * strength;
        rewardDelta = 0.05 * strength;
        break;
      case 'farewell':
        valenceDelta = -0.06 * strength;
        arousalDelta = -0.14 * strength;
        trustDelta = 0.04 * strength;
        break;
      default:
        break;
    }

    return {
      dominantSentiment: bestCluster,
      strength,
      valenceDelta,
      arousalDelta,
      trustDelta,
      mischiefDelta,
      rewardDelta,
      isRuleScold,
    };
  }

  /**
   * Classifies a user sentence embedding into one of 31 intents (30 local world actions + open_conversation).
   * Combines trainable MLP adapter probabilities + cosine-similarity anchor prototypes + user-taught slang.
   */
  public classify(text: string, embedding: Float32Array): EarsRouteResult {
    const sentiment = this.analyzeSentiment(text, embedding);
    const mlpProbs = this.forwardMlp(embedding);

    // Check explicit user-taught slang prototypes first for strong few-shot recall
    let matchedTaughtPhrase: string | null = null;
    const taughtBoost = new Float32Array(EARS_INTENT_COUNT);
    const cleanLower = text.trim().toLowerCase();
    for (const taught of this.taughtPrototypes) {
      const idx = EARS_INTENTS.indexOf(taught.intent);
      if (idx < 0) continue;
      if (taught.phrase.trim().toLowerCase() === cleanLower) {
        taughtBoost[idx] = Math.max(taughtBoost[idx], 1.25);
        matchedTaughtPhrase = taught.phrase;
      } else if (taught.embedding.length === EARS_EMBED_DIM) {
        let sim = 0;
        for (let i = 0; i < EARS_EMBED_DIM; i++) sim += embedding[i] * taught.embedding[i];
        if (sim > 0.58) {
          const boost = (sim - 0.42) * 1.15;
          if (boost > taughtBoost[idx]) {
            taughtBoost[idx] = boost;
            matchedTaughtPhrase = taught.phrase;
          }
        }
      }
    }

    const combined = new Float32Array(EARS_INTENT_COUNT);
    for (let i = 0; i < EARS_INTENT_COUNT; i++) {
      const id = EARS_INTENTS[i];
      let bestCos = -1;
      for (const anchor of this.anchorEmbeddings[id]) {
        const sim = dot384(embedding, anchor);
        if (sim > bestCos) bestCos = sim;
      }
      const cosNorm = Math.max(0, bestCos);
      // Fuse cosine anchor similarity (55%) + trainable MLP adapter (45%) + taught slang boost
      combined[i] = cosNorm * 0.55 + mlpProbs[i] * 0.45 + taughtBoost[i];
    }

    // Light guard: open-ended questions starting with "why/explain/remember/tell me a story" or standee gifts strongly favor Cloud Gemini unless user taught otherwise
    const trimmed = text.trim();
    const looksOpenEnded =
      /\b(standee|craft|gift|story|explain|why do|what do you think|remember that|who are you|meaning of|poem|joke|secret about)\b/i.test(
        trimmed,
      ) ||
      (trimmed.split(/\s+/).length >= 11 && !matchedTaughtPhrase);
    if (looksOpenEnded) {
      const openIdx = EARS_INTENTS.indexOf('open_conversation');
      combined[openIdx] += 0.32;
    }

    let bestIdx = 0;
    let secondIdx = 1;
    for (let i = 0; i < EARS_INTENT_COUNT; i++) {
      if (combined[i] > combined[bestIdx]) {
        secondIdx = bestIdx;
        bestIdx = i;
      } else if (i !== bestIdx && combined[i] > combined[secondIdx]) {
        secondIdx = i;
      }
    }

    const rawScore = combined[bestIdx];
    const margin = Math.max(0, rawScore - combined[secondIdx]);
    const calibratedConfidence = clamp(
      rawScore * 0.85 + margin * 0.65,
      0.05,
      0.99,
    );
    const runnerUpConfidence = clamp(combined[secondIdx] * 0.85, 0.01, 0.95);

    return {
      intent: EARS_INTENTS[bestIdx],
      confidence: calibratedConfidence,
      rawScore,
      margin,
      runnerUpIntent: EARS_INTENTS[secondIdx],
      runnerUpConfidence,
      matchedTaughtPhrase,
      sentiment,
    };
  }

  /**
   * Live on-device learning: teaches Mi a user phrase -> intent mapping.
   * Performs immediate gradient steps on W1/W2 (respecting frozen layers) and persists the prototype.
   */
  public teachPhrase(
    phrase: string,
    embedding: Float32Array,
    targetIntent: EarsIntentId,
    backend: 'onnx' | 'fallback' = 'fallback',
  ): LearnedSlangPrototype {
    const idx = EARS_INTENTS.indexOf(targetIntent);
    const clean = phrase.trim();
    const existing = this.taughtPrototypes.find(
      (p) => p.phrase.trim().toLowerCase() === clean.toLowerCase(),
    );
    const proto: LearnedSlangPrototype = existing
      ? {
          ...existing,
          intent: targetIntent,
          embedding: Array.from(embedding),
          backend,
          createdAt: Date.now(),
        }
      : {
          id: `slang_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
          phrase: clean,
          intent: targetIntent,
          embedding: Array.from(embedding),
          backend,
          createdAt: Date.now(),
        };

    if (existing) {
      this.taughtPrototypes = this.taughtPrototypes.map((p) =>
        p.id === existing.id ? proto : p,
      );
    } else {
      this.taughtPrototypes = [proto, ...this.taughtPrototypes].slice(0, 64);
    }

    if (idx >= 0) {
      // Run 10 crisp online SGD steps so the MLP adapter shifts immediately
      for (let step = 0; step < 10; step++) {
        this.trainStepInternal(embedding, idx, 0.12, step === 0);
      }
    }
    return proto;
  }

  public removeTaughtPhrase(id: string): void {
    this.taughtPrototypes = this.taughtPrototypes.filter((p) => p.id !== id);
  }

  // --- Neural Lab Layer Access & Mutations ---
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
    if (layerId === 'ears_w1') return this.w1;
    if (layerId === 'ears_w2') return this.w2;
    return null;
  }

  public serialize(): SerializedEarsBrain {
    return {
      version: 1,
      w1: Array.from(this.w1),
      b1: Array.from(this.b1),
      w2: Array.from(this.w2),
      b2: Array.from(this.b2),
      frozenLayers: Array.from(this.frozenLayers),
      learningUpdates: this.learningUpdates,
      taughtPrototypes: this.taughtPrototypes,
    };
  }

  public deserialize(data: unknown): boolean {
    if (!data || typeof data !== 'object') return false;
    const d = data as Partial<SerializedEarsBrain>;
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
    this.frozenLayers = new Set(Array.isArray(d.frozenLayers) ? d.frozenLayers : []);
    this.learningUpdates = Number(d.learningUpdates) || 0;
    this.taughtPrototypes = Array.isArray(d.taughtPrototypes) ? d.taughtPrototypes : [];
    return true;
  }

  public resetToNewborn(): void {
    this.frozenLayers.clear();
    this.taughtPrototypes = [];
    this.undoStack = [];
    this.initWeights(42107);
    this.bootstrapFromAnchors(4);
  }
}
