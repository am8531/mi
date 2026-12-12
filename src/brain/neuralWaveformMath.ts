/**
 * Smooth Neural Waveform & Telemetry Math (`neuralWaveformMath.ts`)
 * -----------------------------------------------------------------
 * Pure helpers powering 60 FPS continuous Ears & Eyes waveforms in `Brain Flow`:
 *  - Exponential smoothing (`0.88 * prev + 0.12 * target`)
 *  - Living neural baseline when Slot 2 / local brain is active (never drops dead)
 *  - Real sliding-window packets/sec calculation
 */

export const WAVEFORM_SMOOTH_ALPHA = 0.12;
export const WAVEFORM_SMOOTH_DECAY = 0.88;

/**
 * Exponential smoothing step: `0.88 * prev + 0.12 * target`, clamped to [0, 1].
 */
export function smoothWaveformLevel(prev: number, target: number): number {
  const safePrev = Number.isFinite(prev) ? prev : 0;
  const safeTarget = Number.isFinite(target) ? target : 0;
  const next = WAVEFORM_SMOOTH_DECAY * safePrev + WAVEFORM_SMOOTH_ALPHA * safeTarget;
  return Math.max(0, Math.min(1, next));
}

/**
 * Computes real packets/sec from an array of event timestamps over a sliding time window.
 */
export function computePacketsPerSec(
  timestamps: ReadonlyArray<number>,
  nowMs: number,
  windowMs = 10_000,
): number {
  if (timestamps.length === 0 || windowMs <= 0) return 0;
  const cutoff = nowMs - windowMs;
  let count = 0;
  for (let i = timestamps.length - 1; i >= 0; i -= 1) {
    if (timestamps[i] >= cutoff) {
      count += 1;
    } else {
      break;
    }
  }
  return Number((count / (windowMs / 1000)).toFixed(2));
}

/**
 * Computes the continuous target excitation [0..1] for an Ears or Eyes neural lane:
 *  - Subtle living neural baseline when connected (slot 2 or local cortex), never flatlining
 *  - Smooth exponential pulse spike whenever a real text/vision embedding completes
 */
export function computeNeuralLaneTarget(params: {
  connected: boolean;
  lastPulseAt: number;
  nowMs: number;
  phaseRad: number;
  pulseHalfLifeMs?: number;
}): number {
  const halfLife = params.pulseHalfLifeMs ?? 650;
  const baseFloor = params.connected ? 0.22 : 0.08;
  const livingWave = params.connected
    ? 0.06 * Math.sin(params.phaseRad) + 0.03 * Math.sin(params.phaseRad * 2.3 + 0.7)
    : 0.02 * Math.sin(params.phaseRad * 0.6);

  let spike = 0;
  if (params.lastPulseAt > 0) {
    const ageMs = Math.max(0, params.nowMs - params.lastPulseAt);
    if (ageMs < halfLife * 5) {
      spike = 0.68 * Math.exp((-Math.LN2 * ageMs) / halfLife);
    }
  }

  return Math.max(0.03, Math.min(1, baseFloor + livingWave + spike));
}
