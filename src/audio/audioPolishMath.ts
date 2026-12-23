import type { CarouselEra } from '../store/carouselStore';

export interface BgmDuckState {
  isSpeaking: boolean;
  mailOpen: boolean;
  quietEmotion: boolean;
  era: CarouselEra | string;
}

export interface BgmDuckTarget {
  gainScale: number;
  lowpassHz: number;
  /** Smoothing time constant (seconds) for exponential Web Audio ramp. */
  timeConstantSec: number;
}

export interface EraAudioProfile {
  gainMul: number;
  lowpassHz: number;
  footstepFilterHz: number;
  footstepNoiseGainMul: number;
}

/**
 * Resolves subtle acoustic coloration & volume balance for each Project Carousel era
 * so era shifts crossfade smoothly instead of sounding identical.
 */
export function computeEraAudioProfile(era: CarouselEra | string): EraAudioProfile {
  switch (era) {
    case 'white_void':
      return {
        gainMul: 0.54,
        lowpassHz: 1450,
        footstepFilterHz: 780,
        footstepNoiseGainMul: 0.65,
      };
    case 'twilight':
      return {
        gainMul: 0.84,
        lowpassHz: 2250,
        footstepFilterHz: 560,
        footstepNoiseGainMul: 0.92,
      };
    case 'ep12_winter':
      return {
        gainMul: 0.96,
        lowpassHz: 3400,
        footstepFilterHz: 480,
        footstepNoiseGainMul: 1.05,
      };
    case 'daylight_void':
    default:
      return {
        gainMul: 1.0,
        lowpassHz: 4800,
        footstepFilterHz: 660,
        footstepNoiseGainMul: 0.85,
      };
  }
}

/**
 * Returns true for quiet, introspective emotions that gently soften BGM presence.
 */
export function isQuietBgmEmotion(emotion: string | null | undefined): boolean {
  const e = (emotion || '').trim().toLowerCase();
  return (
    e === 'sad' ||
    e === 'lonely' ||
    e === 'wistful' ||
    e === 'gloomy_shadow' ||
    e === 'lonely_wistful' ||
    e === 'touched_teary'
  );
}

/**
 * Computes target ducking gain, low-pass warmth cutoff, and exponential time constant
 * for the shared BGM duck/era bus (both pianoBus & waltzBus stay strictly isolated upstream!).
 */
export function computeBgmDuckTarget(state: BgmDuckState): BgmDuckTarget {
  const eraProf = computeEraAudioProfile(state.era);
  let duckGain = 1.0;
  let duckCutoffHz = eraProf.lowpassHz;
  let timeConstantSec = 0.55;

  if (state.mailOpen) {
    duckGain = Math.min(duckGain, 0.48);
    duckCutoffHz = Math.min(duckCutoffHz, 1650);
    timeConstantSec = 0.24;
  }
  if (state.isSpeaking) {
    duckGain = Math.min(duckGain, 0.58);
    duckCutoffHz = Math.min(duckCutoffHz, 2100);
    timeConstantSec = 0.16;
  }
  if (state.quietEmotion) {
    duckGain = Math.min(duckGain, 0.72);
    duckCutoffHz = Math.min(duckCutoffHz, 1900);
    if (!state.isSpeaking && !state.mailOpen) {
      timeConstantSec = 0.65;
    }
  }

  return {
    gainScale: Math.max(0.28, Math.min(1.0, eraProf.gainMul * duckGain)),
    lowpassHz: Math.max(1200, Math.min(5200, duckCutoffHz)),
    timeConstantSec,
  };
}

export interface FoleyVariation {
  pitchMul: number;
  gainMul: number;
  filterMul: number;
  durationMul: number;
}

/**
 * Computes subtle organic pitch, velocity, filter, and duration jitter
 * so repeated footsteps, paper pops, pen strokes, and carousel clicks never sound robotic.
 */
export function computeFoleyVariation(
  kind: 'footstep' | 'paper' | 'pen' | 'crank' | 'latch',
  stepIndex: number,
  rand01: number,
): FoleyVariation {
  const r = Math.max(0, Math.min(1, Number.isFinite(rand01) ? rand01 : 0.5));
  const centered = r * 2 - 1; // -1..+1
  const alt = stepIndex % 2 === 0 ? -1 : 1;

  switch (kind) {
    case 'footstep':
      return {
        pitchMul: 1 + alt * 0.045 + centered * 0.045,
        gainMul: 0.90 + r * 0.22,
        filterMul: 0.88 + r * 0.26,
        durationMul: 0.92 + r * 0.16,
      };
    case 'paper':
      return {
        pitchMul: 0.90 + r * 0.22,
        gainMul: 0.88 + r * 0.24,
        filterMul: 0.84 + r * 0.34,
        durationMul: 0.88 + r * 0.26,
      };
    case 'pen':
      return {
        pitchMul: 0.86 + r * 0.30,
        gainMul: 0.80 + r * 0.36,
        filterMul: 0.82 + r * 0.38,
        durationMul: 0.84 + r * 0.34,
      };
    case 'crank':
      return {
        pitchMul: 0.91 + r * 0.20 + (stepIndex % 4) * 0.015,
        gainMul: 0.88 + r * 0.22,
        filterMul: 0.92 + r * 0.18,
        durationMul: 0.90 + r * 0.20,
      };
    case 'latch':
    default:
      return {
        pitchMul: 0.94 + r * 0.12,
        gainMul: 0.90 + r * 0.18,
        filterMul: 0.92 + r * 0.16,
        durationMul: 0.94 + r * 0.14,
      };
  }
}
