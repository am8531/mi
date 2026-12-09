import type { CompanionMood } from '../types';

export const MI_EMOTIONS = [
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
  'restless',
  'sleepy_drowsy',
] as const;

export type MiEmotionId = (typeof MI_EMOTIONS)[number];
export const EMOTION_COUNT = MI_EMOTIONS.length; // 18

export type MiAttitudeStance =
  | 'avoidant'
  | 'seeking_closeness'
  | 'sulky'
  | 'playful'
  | 'warm_attached'
  | 'quiet_observant';

export interface AffectiveCore4D {
  valence: number; // -1 (sad/sulky) .. +1 (warm/joyful)
  arousal: number; // 0 (drowsy) .. 1 (giddy/startled/restless)
  socialOpenness: number; // -1 (bashful/avoidant/sulky) .. +1 (clinging/warm/open)
  mischief: number; // 0 (earnest/gentle) .. 1 (smug/cheeky/quirky)
}

export interface InternalDrives {
  energy: number; // 0..1
  curiosity: number; // 0..1
  loneliness: number; // 0..1
  trust: number; // 0..1
  shyness: number; // 0..1
  playfulness: number; // 0..1
  patience: number; // 0..1
  attachment: number; // 0..1
  overstimulation: number; // 0..1
}

export interface EmotionMetadata {
  id: MiEmotionId;
  label: string;
  shortLabel: string;
  legacyMood: CompanionMood;
  color: string;
  /** Target 4D affective prototype [valence, arousal, socialOpenness, mischief] */
  proto4D: [number, number, number, number];
  /** Preferred MoE expert affinities [playful, shy, lonely, mischievous, dreamy, quirky] */
  expertBias: [number, number, number, number, number, number];
  attitude: MiAttitudeStance;
}

export const EMOTION_METADATA: Record<MiEmotionId, EmotionMetadata> = {
  happy: {
    id: 'happy',
    label: 'Happy',
    shortLabel: 'happy',
    legacyMood: 'happy',
    color: '#3e644a',
    proto4D: [0.65, 0.56, 0.55, 0.25],
    expertBias: [0.55, 0.05, 0.05, 0.12, 0.1, 0.13],
    attitude: 'warm_attached',
  },
  joyful_giddy: {
    id: 'joyful_giddy',
    label: 'Joyful & Giddy',
    shortLabel: 'giddy',
    legacyMood: 'happy',
    color: '#2e7d55',
    proto4D: [0.95, 0.88, 0.82, 0.48],
    expertBias: [0.75, 0.0, 0.0, 0.12, 0.0, 0.25],
    attitude: 'playful',
  },
  tender: {
    id: 'tender',
    label: 'Tender',
    shortLabel: 'tender',
    legacyMood: 'happy',
    color: '#9c4e66',
    proto4D: [0.72, 0.36, 0.9, 0.08],
    expertBias: [0.22, 0.14, 0.18, 0.0, 0.36, 0.1],
    attitude: 'warm_attached',
  },
  cozy: {
    id: 'cozy',
    label: 'Cozy',
    shortLabel: 'cozy',
    legacyMood: 'happy',
    color: '#7a5a2c',
    proto4D: [0.52, 0.24, 0.68, 0.1],
    expertBias: [0.16, 0.08, 0.12, 0.04, 0.52, 0.08],
    attitude: 'warm_attached',
  },
  curious: {
    id: 'curious',
    label: 'Curious',
    shortLabel: 'curious',
    legacyMood: 'curious',
    color: '#313466',
    proto4D: [0.25, 0.62, 0.35, 0.38],
    expertBias: [0.3, 0.08, 0.06, 0.18, 0.08, 0.42],
    attitude: 'quiet_observant',
  },
  awe_struck: {
    id: 'awe_struck',
    label: 'Awe-Struck',
    shortLabel: 'awe',
    legacyMood: 'surprised',
    color: '#3a4f7a',
    proto4D: [0.58, 0.72, 0.45, 0.15],
    expertBias: [0.25, 0.1, 0.08, 0.05, 0.2, 0.45],
    attitude: 'quiet_observant',
  },
  mischievous: {
    id: 'mischievous',
    label: 'Mischievous',
    shortLabel: 'mischievous',
    legacyMood: 'smug',
    color: '#6b3e73',
    proto4D: [0.46, 0.74, 0.42, 0.92],
    expertBias: [0.34, 0.0, 0.0, 0.68, 0.0, 0.3],
    attitude: 'playful',
  },
  smug: {
    id: 'smug',
    label: 'Smug',
    shortLabel: 'smug',
    legacyMood: 'smug',
    color: '#5a3a66',
    proto4D: [0.32, 0.48, 0.2, 0.85],
    expertBias: [0.14, 0.0, 0.0, 0.78, 0.06, 0.14],
    attitude: 'playful',
  },
  shy: {
    id: 'shy',
    label: 'Shy',
    shortLabel: 'shy',
    legacyMood: 'curious',
    color: '#78627a',
    proto4D: [0.08, 0.46, -0.62, 0.12],
    expertBias: [0.06, 0.78, 0.14, 0.0, 0.1, 0.08],
    attitude: 'avoidant',
  },
  bashful_flustered: {
    id: 'bashful_flustered',
    label: 'Bashful & Flustered',
    shortLabel: 'flustered',
    legacyMood: 'surprised',
    color: '#b34b68',
    proto4D: [0.18, 0.78, -0.82, 0.1],
    expertBias: [0.08, 0.9, 0.04, 0.0, 0.0, 0.18],
    attitude: 'avoidant',
  },
  lonely: {
    id: 'lonely',
    label: 'Lonely',
    shortLabel: 'lonely',
    legacyMood: 'sad',
    color: '#4e3c5c',
    proto4D: [-0.52, 0.26, 0.32, 0.06],
    expertBias: [0.0, 0.16, 0.82, 0.0, 0.24, 0.04],
    attitude: 'seeking_closeness',
  },
  wistful: {
    id: 'wistful',
    label: 'Wistful',
    shortLabel: 'wistful',
    legacyMood: 'sad',
    color: '#524b69',
    proto4D: [-0.26, 0.24, 0.22, 0.12],
    expertBias: [0.04, 0.14, 0.66, 0.02, 0.34, 0.12],
    attitude: 'seeking_closeness',
  },
  sad: {
    id: 'sad',
    label: 'Sad',
    shortLabel: 'sad',
    legacyMood: 'sad',
    color: '#3f455e',
    proto4D: [-0.78, 0.2, -0.18, 0.02],
    expertBias: [0.0, 0.18, 0.86, 0.0, 0.26, 0.0],
    attitude: 'seeking_closeness',
  },
  pouty: {
    id: 'pouty',
    label: 'Pouty',
    shortLabel: 'pouty',
    legacyMood: 'annoyed',
    color: '#8c3d3d',
    proto4D: [-0.38, 0.58, -0.46, 0.55],
    expertBias: [0.08, 0.22, 0.12, 0.54, 0.0, 0.14],
    attitude: 'sulky',
  },
  sulky: {
    id: 'sulky',
    label: 'Sulky',
    shortLabel: 'sulky',
    legacyMood: 'annoyed',
    color: '#7a2f32',
    proto4D: [-0.66, 0.44, -0.78, 0.34],
    expertBias: [0.0, 0.34, 0.3, 0.42, 0.08, 0.04],
    attitude: 'sulky',
  },
  startled: {
    id: 'startled',
    label: 'Startled',
    shortLabel: 'startled',
    legacyMood: 'surprised',
    color: '#9c5c2e',
    proto4D: [-0.15, 0.94, -0.52, 0.1],
    expertBias: [0.1, 0.52, 0.0, 0.0, 0.0, 0.48],
    attitude: 'avoidant',
  },
  restless: {
    id: 'restless',
    label: 'Restless',
    shortLabel: 'restless',
    legacyMood: 'curious',
    color: '#4e527a',
    proto4D: [0.1, 0.82, 0.12, 0.62],
    expertBias: [0.42, 0.04, 0.08, 0.36, 0.0, 0.55],
    attitude: 'playful',
  },
  sleepy_drowsy: {
    id: 'sleepy_drowsy',
    label: 'Sleepy & Drowsy',
    shortLabel: 'drowsy',
    legacyMood: 'sleepy',
    color: '#5a5f78',
    proto4D: [0.08, 0.08, 0.15, 0.05],
    expertBias: [0.0, 0.08, 0.18, 0.0, 0.9, 0.04],
    attitude: 'quiet_observant',
  },
};

export function createDefaultDrives(): InternalDrives {
  return {
    energy: 0.76,
    curiosity: 0.64,
    loneliness: 0.34,
    trust: 0.38,
    shyness: 0.56,
    playfulness: 0.52,
    patience: 0.84,
    attachment: 0.42,
    overstimulation: 0.12,
  };
}

export function createDefaultAffective4D(): AffectiveCore4D {
  return {
    valence: 0.08,
    arousal: 0.44,
    socialOpenness: 0.05,
    mischief: 0.24,
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function emotionToCompanionMood(emotion: MiEmotionId): CompanionMood {
  return EMOTION_METADATA[emotion]?.legacyMood ?? 'neutral';
}

export interface EmotionSensoryContext {
  cameraClose: number; // 0..1 (1 = zoomed right into her)
  cameraStareSec: number; // seconds
  cameraShake: number; // 0..1
  headPat: number; // 0..1
  cheekRub: number; // 0..1
  bodyHold: number; // 0..1
  rapidPoke: number; // 0..1
  isNapping: boolean;
  isLateNight: boolean;
  isUserDrawing: boolean;
  sulkyTimerSec: number;
  startledTimerSec: number;
  recentUndoCount: number;
}

export interface EmotionResolution {
  dominant: MiEmotionId;
  secondary: MiEmotionId;
  attitude: MiAttitudeStance;
  scores: Record<MiEmotionId, number>;
  affective4D: AffectiveCore4D;
}

/**
 * Smoothly updates Mi's 4D affective core from her internal drives & immediate sensory context.
 */
export function stepAffectiveCore4D(
  cur: AffectiveCore4D,
  drives: InternalDrives,
  ctx: EmotionSensoryContext,
  dtSec: number,
  neuralAffectDeltas?: [number, number, number, number],
): AffectiveCore4D {
  const calmTrust = clamp(drives.trust * 0.6 + drives.attachment * 0.4, 0, 1);
  const shyZoomPressure = ctx.cameraClose * Math.max(0, drives.shyness - calmTrust * 0.72);

  // Target 4D coordinates grounded in drives + immediate context
  let targetValence =
    0.55 * (drives.trust - 0.35) +
    0.35 * (drives.playfulness - 0.45) +
    0.32 * (ctx.headPat + ctx.cheekRub + ctx.bodyHold) -
    0.65 * Math.max(0, drives.loneliness - 0.52) -
    0.72 * Math.max(0, 0.55 - drives.patience) -
    0.55 * ctx.rapidPoke -
    0.35 * Math.min(1, ctx.sulkyTimerSec / 14);

  let targetArousal =
    0.45 * drives.energy +
    0.35 * drives.playfulness +
    0.25 * drives.curiosity +
    0.42 * drives.overstimulation +
    0.3 * shyZoomPressure +
    (ctx.startledTimerSec > 0 ? 0.45 : 0) -
    (ctx.isNapping ? 0.55 : 0) -
    (ctx.isLateNight ? 0.22 : 0);

  let targetSocial =
    0.62 * calmTrust +
    0.38 * (ctx.headPat + ctx.bodyHold) +
    0.22 * (ctx.isUserDrawing ? 1 : 0) +
    0.24 * Math.max(0, drives.loneliness - 0.58) * (1 - drives.shyness * 0.6) -
    0.85 * drives.shyness * (0.45 + 0.85 * ctx.cameraClose) -
    0.8 * Math.min(1, ctx.sulkyTimerSec / 10) -
    0.65 * ctx.rapidPoke -
    0.4 * drives.overstimulation;

  let targetMischief =
    0.38 * drives.playfulness +
    0.12 * drives.curiosity -
    0.35 * drives.shyness -
    0.18 * calmTrust -
    0.4 * Math.max(0, drives.loneliness - 0.55) +
    0.22 * (drives.patience < 0.45 ? 0.5 : 0) -
    (ctx.isNapping ? 0.4 : 0);

  if (neuralAffectDeltas) {
    targetValence += neuralAffectDeltas[0] * 0.28;
    targetArousal += neuralAffectDeltas[1] * 0.22;
    targetSocial += neuralAffectDeltas[2] * 0.28;
    targetMischief += neuralAffectDeltas[3] * 0.25;
  }

  targetValence = clamp(targetValence, -1, 1);
  targetArousal = clamp(targetArousal, 0.04, 1);
  targetSocial = clamp(targetSocial, -1, 1);
  targetMischief = clamp(targetMischief, 0, 1);

  const alpha = 1 - Math.exp(-dtSec * 1.4);
  return {
    valence: clamp(cur.valence + (targetValence - cur.valence) * alpha, -1, 1),
    arousal: clamp(cur.arousal + (targetArousal - cur.arousal) * alpha, 0.02, 1),
    socialOpenness: clamp(
      cur.socialOpenness + (targetSocial - cur.socialOpenness) * alpha,
      -1,
      1,
    ),
    mischief: clamp(cur.mischief + (targetMischief - cur.mischief) * alpha, 0, 1),
  };
}

/**
 * Resolves all 18 discrete emotions + dominant attitude stance continuously from:
 * - 4D Affective Core
 * - Internal Drives
 * - Immediate sensory context
 * - Neural Emotion Head affinities (18 floats)
 */
export function resolveEmotionState(
  affect4D: AffectiveCore4D,
  drives: InternalDrives,
  ctx: EmotionSensoryContext,
  neuralEmotionLogits?: Float32Array | number[],
): EmotionResolution {
  const scores = {} as Record<MiEmotionId, number>;
  const calmTrust = clamp(drives.trust * 0.6 + drives.attachment * 0.4, 0, 1);

  let bestId: MiEmotionId = 'curious';
  let bestScore = -Infinity;
  let secondId: MiEmotionId = 'cozy';
  let secondScore = -Infinity;

  for (let i = 0; i < EMOTION_COUNT; i++) {
    const id = MI_EMOTIONS[i];
    const meta = EMOTION_METADATA[id];
    const [pv, pa, ps, pm] = meta.proto4D;

    // Negative squared Euclidean distance in 4D affective space
    const dv = affect4D.valence - pv;
    const da = (affect4D.arousal - pa) * 1.2;
    const ds = affect4D.socialOpenness - ps;
    const dm = (affect4D.mischief - pm) * 1.1;
    let score = -(dv * dv + da * da + ds * ds + dm * dm);

    // Neural Emotion Head contribution (smooth trainable modulation)
    if (neuralEmotionLogits && i < neuralEmotionLogits.length) {
      const nl = neuralEmotionLogits[i];
      if (Number.isFinite(nl)) {
        score += clamp(nl, -2, 2) * 0.34;
      }
    }

    // Grounded drive & situational salience boosts so emotions deeply track lived experience
    switch (id) {
      case 'sleepy_drowsy':
        score += (ctx.isNapping ? 1.85 : 0) + Math.max(0, 0.36 - drives.energy) * 3.1 + (ctx.isLateNight ? 0.35 : 0);
        break;
      case 'startled':
        score += (ctx.startledTimerSec > 0 ? 1.65 : 0) + drives.overstimulation * 0.55;
        break;
      case 'sulky':
        score +=
          (ctx.sulkyTimerSec > 4 ? 1.35 : ctx.sulkyTimerSec > 0 ? 0.75 : 0) +
          Math.max(0, 0.38 - drives.patience) * 2.2 +
          ctx.recentUndoCount * 0.42;
        break;
      case 'pouty':
        score +=
          ctx.rapidPoke * 1.35 +
          (ctx.sulkyTimerSec > 0 ? 0.65 : 0) +
          Math.max(0, 0.48 - drives.patience) * 1.5;
        break;
      case 'bashful_flustered': {
        const shyZoom = ctx.cameraClose * Math.max(0, drives.shyness - calmTrust * 0.65);
        score +=
          shyZoom * 2.2 +
          (drives.shyness > 0.68 && ctx.cameraStareSec > 2.0 ? 0.75 : 0) +
          (drives.shyness > 0.62 && ctx.cheekRub > 0.3 ? 0.55 : 0);
        break;
      }
      case 'shy': {
        const shyDelta = Math.max(0, drives.shyness - calmTrust * 0.52);
        score += shyDelta * 1.65 + (ctx.cameraClose > 0.35 ? shyDelta * 0.7 : 0);
        break;
      }
      case 'lonely':
        score += Math.max(0, drives.loneliness - 0.55) * 2.6;
        break;
      case 'wistful':
        score += Math.max(0, drives.loneliness - 0.42) * 1.45 + (ctx.isLateNight ? 0.2 : 0);
        break;
      case 'sad':
        score +=
          Math.max(0, drives.loneliness - 0.72) * 1.8 +
          Math.max(0, -affect4D.valence - 0.45) * 1.2;
        break;
      case 'tender':
        score +=
          (ctx.headPat * 0.85 + ctx.bodyHold * 1.1 + ctx.cheekRub * 0.65) +
          Math.max(0, calmTrust - 0.52) * 1.35 +
          (calmTrust > 0.62 && ctx.cameraClose > 0.4 ? 0.75 : 0);
        break;
      case 'cozy':
        score +=
          Math.max(0, calmTrust - 0.45) * 0.9 +
          (drives.energy > 0.25 && drives.energy < 0.62 ? 0.32 : 0) +
          (ctx.bodyHold > 0.25 ? 0.5 : 0);
        break;
      case 'joyful_giddy':
        score +=
          Math.max(0, drives.playfulness - 0.68) * 1.65 +
          Math.max(0, drives.energy - 0.68) * 1.15 +
          (drives.playfulness > 0.85 && drives.energy > 0.75 ? 0.45 : 0) +
          (ctx.headPat > 0.4 && drives.playfulness > 0.58 ? 0.65 : 0);
        break;
      case 'mischievous':
        score +=
          Math.max(0, drives.playfulness - 0.80) * 1.1 +
          Math.max(0, affect4D.mischief - 0.65) * 1.15 -
          drives.shyness * 0.45 -
          Math.max(0, calmTrust - 0.6) * 0.35;
        break;
      case 'smug':
        score += Math.max(0, affect4D.mischief - 0.72) * 1.1 - Math.max(0, calmTrust - 0.6) * 0.25;
        break;
      case 'awe_struck':
        score += (ctx.isUserDrawing ? 0.65 : 0) + Math.max(0, drives.curiosity - 0.78) * 1.0;
        break;
      case 'curious':
        score += Math.max(0, drives.curiosity - 0.45) * 1.15 + (ctx.isUserDrawing ? 0.4 : 0);
        break;
      case 'restless':
        score +=
          Math.max(0, drives.energy - 0.72) * 0.85 +
          Math.max(0, drives.overstimulation - 0.35) * 1.15 +
          Math.max(0, drives.playfulness - 0.6) * 0.55;
        break;
      case 'happy':
        score += Math.max(0, drives.trust - 0.4) * 0.75 + ctx.headPat * 0.4;
        break;
    }

    scores[id] = score;
    if (score > bestScore) {
      secondScore = bestScore;
      secondId = bestId;
      bestScore = score;
      bestId = id;
    } else if (score > secondScore) {
      secondScore = score;
      secondId = id;
    }
  }

  // Derive overarching behavioral attitude stance
  let attitude: MiAttitudeStance = EMOTION_METADATA[bestId].attitude;
  if (ctx.sulkyTimerSec > 2.5 || bestId === 'sulky' || bestId === 'pouty') {
    attitude = 'sulky';
  } else if (
    bestId === 'bashful_flustered' ||
    (bestId === 'shy' && drives.shyness > calmTrust + 0.12)
  ) {
    attitude = 'avoidant';
  } else if (
    bestId === 'lonely' ||
    bestId === 'wistful' ||
    bestId === 'sad' ||
    drives.loneliness > 0.68
  ) {
    attitude = 'seeking_closeness';
  } else if (
    bestId === 'tender' ||
    bestId === 'cozy' ||
    (calmTrust > 0.64 && affect4D.valence > 0.2)
  ) {
    attitude = 'warm_attached';
  } else if (
    bestId === 'mischievous' ||
    bestId === 'smug' ||
    bestId === 'joyful_giddy' ||
    bestId === 'restless'
  ) {
    attitude = 'playful';
  }

  return {
    dominant: bestId,
    secondary: secondId,
    attitude,
    scores,
    affective4D: affect4D,
  };
}
