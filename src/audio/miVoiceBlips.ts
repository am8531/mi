import type { CompanionMood, VoicePitchOption } from '../types.ts';
import { miConfigRef } from '../config/miTuneConfig';

export interface VoiceBlipParams {
  freqHz: number;
  endFreqHz: number;
  durationSec: number;
  waveform: OscillatorType;
  gain: number;
}

export interface KeyClickParams {
  freqHz: number;
  endFreqHz: number;
  durationSec: number;
  gain: number;
}

const VOICE_PITCH_MULTIPLIER: Record<VoicePitchOption, number> = {
  low: 0.94,
  warm: 1.0,
  bright: 1.06,
};

/**
 * Pure soft-sine vocal blip calculator (Project Carousel warm whisper cadence, never 8-bit R2-D2).
 * - Always pure 'sine' routed through an 850Hz low-pass filter
 * - Tight warm base register 430Hz–510Hz varying only ±22Hz per character
 * - Subtle mood nudges (+30Hz happy/surprised, -35Hz sleepy/sad)
 * - Soft peak gain <= 0.045, 6ms attack, 30ms decay (24ms when pouty/annoyed)
 */
export function computeVoiceBlipParams(
  mood: CompanionMood,
  charCode: number,
  voicePitch: VoicePitchOption = 'warm',
  expressionHint?: string | null,
): VoiceBlipParams {
  const pitchMult = VOICE_PITCH_MULTIPLIER[voicePitch] ?? 1.0;
  // Deterministic per-character jitter strictly bounded to ±22Hz
  const charHash = (((Math.abs(charCode) % 11) - 5) / 5) * 22;

  const baseHz = 470; // center of tight 430–510Hz warm register
  let moodOffsetHz = 0;
  let endMult = 1.005;
  let durationSec = 0.036; // 6ms attack + 30ms smooth exponential decay
  const waveform: OscillatorType = 'sine';
  let gain = 0.045;

  switch (mood) {
    case 'happy':
    case 'surprised':
      moodOffsetHz = 30;
      endMult = 1.018;
      durationSec = 0.036;
      gain = 0.045;
      break;
    case 'curious':
      moodOffsetHz = 8;
      endMult = 1.012;
      durationSec = 0.036;
      gain = 0.043;
      break;
    case 'sad':
    case 'sleepy':
      moodOffsetHz = -35;
      endMult = 0.985;
      durationSec = 0.038;
      gain = 0.036;
      break;
    case 'annoyed':
    case 'smug':
      moodOffsetHz = -10;
      endMult = 0.982;
      durationSec = 0.03; // 6ms attack + 24ms crisp soft decay
      gain = 0.042;
      break;
    case 'confused':
      moodOffsetHz = 4;
      endMult = 1.01;
      durationSec = 0.036;
      gain = 0.041;
      break;
    case 'focused':
    case 'neutral':
    default:
      moodOffsetHz = 0;
      endMult = 1.005;
      durationSec = 0.036;
      gain = 0.044;
      break;
  }

  // Fine-grained expression shading (huffy/sulky, sleepy/dreamy, shy/flustered, playful/smug)
  const hint = (expressionHint || '').trim().toLowerCase();
  if (hint) {
    if (
      hint.includes('huffy') ||
      hint.includes('pout') ||
      hint.includes('tsundere') ||
      hint.includes('sulky') ||
      hint.includes('gloomy')
    ) {
      // Slightly sharper & curter cadence
      moodOffsetHz = -6;
      endMult = 0.968;
      durationSec = 0.026;
      gain = 0.044;
    } else if (
      hint.includes('sleepy') ||
      hint.includes('dream') ||
      hint.includes('zen') ||
      hint.includes('wistful')
    ) {
      // Softer & slower lullaby tone
      moodOffsetHz = -38;
      endMult = 0.982;
      durationSec = 0.044;
      gain = 0.032;
    } else if (
      hint.includes('shy') ||
      hint.includes('fluster') ||
      hint.includes('embarrass') ||
      hint.includes('awkward')
    ) {
      // Slightly higher & hesitant delicate whisper
      moodOffsetHz = 22;
      endMult = 1.015;
      durationSec = 0.034;
      gain = 0.035;
    } else if (
      hint.includes('smug') ||
      hint.includes('playful') ||
      hint.includes('teasing') ||
      hint.includes('cheeky') ||
      hint.includes('scheming')
    ) {
      // Lilting playful bounce
      moodOffsetHz = 16;
      endMult = 1.032;
      durationSec = 0.033;
      gain = 0.044;
    }
  }

  const registerHz = Math.max(430, Math.min(510, baseHz + charHash));
  const freqHz = Math.max(360, Math.min(600, (registerHz + moodOffsetHz) * pitchMult));
  const endFreqHz = Math.max(340, Math.min(620, freqHz * endMult));

  return {
    freqHz,
    endFreqHz,
    durationSec,
    waveform,
    gain,
  };
}

/**
 * Tiny soft pencil/key tap when typing in the chat bar.
 */
export function computeKeyClickParams(charCode = 65): KeyClickParams {
  const jitter = ((charCode % 7) - 3) * 28;
  const freqHz = Math.max(680, Math.min(1150, 910 + jitter));
  return {
    freqHz,
    endFreqHz: freqHz * 0.62,
    durationSec: 0.016,
    gain: 0.024,
  };
}

/**
 * Zero-dependency Web Audio API procedural vocal blip & soft key-click synth.
 */
class MiVoiceBlipsEngine {
  private ctx: AudioContext | null = null;
  private enabled = true;
  private muted = false;
  private masterVolume = 0.82;
  private voicePitch: VoicePitchOption = 'warm';
  private lastBlipAt = 0;

  private ensureContext(): AudioContext | null {
    if (this.muted || !this.enabled || typeof window === 'undefined') return null;
    if (!this.ctx) {
      const Ctx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext })
          .webkitAudioContext;
      if (!Ctx) return null;
      try {
        this.ctx = new Ctx();
      } catch {
        return null;
      }
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  public setEnabled(enabled: boolean): void {
    this.enabled = enabled;
  }

  public isEnabled(): boolean {
    return this.enabled;
  }

  public setMuted(muted: boolean): void {
    this.muted = muted;
  }

  public setMasterVolume(vol: number): void {
    this.masterVolume = Math.max(0, Math.min(1, vol));
  }

  public setVoicePitch(pitch: VoicePitchOption): void {
    this.voicePitch = pitch;
  }

  public unlock(): void {
    this.ensureContext();
  }

  public playVoiceBlip(
    mood: CompanionMood,
    charCode: number,
    expressionHint?: string | null,
  ): void {
    const ba = miConfigRef.current.bodyAudio;
    const effectiveMaster = ba.muted || this.muted ? 0 : this.masterVolume * ba.masterVolume;
    const effectiveVoiceVol = effectiveMaster * ba.voiceBlipsVolume;
    if (!this.enabled || effectiveVoiceVol <= 0.001) return;
    const nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const minGapMs =
      expressionHint && (expressionHint.includes('sleepy') || expressionHint.includes('dream'))
        ? 68
        : expressionHint && (expressionHint.includes('huffy') || expressionHint.includes('tsundere'))
          ? 44
          : 52;
    if (nowMs - this.lastBlipAt < minGapMs) return;
    this.lastBlipAt = nowMs;

    const ctx = this.ensureContext();
    if (!ctx) return;

    const p = computeVoiceBlipParams(mood, charCode, this.voicePitch, expressionHint);
    // Apply live pitch register, variance, and low-pass warmth overrides from Deep Control Center
    const baseRatio = ba.baseVoicePitchHz / 470;
    const jitterRatio = ba.pitchVarianceHz / 22;
    const defaultJitter = (((Math.abs(charCode) % 11) - 5) / 5) * 22;
    const extraJitter = defaultJitter * (jitterRatio - 1);
    const liveFreq = Math.max(220, Math.min(920, p.freqHz * baseRatio + extraJitter));
    const endRatio = p.endFreqHz / Math.max(1, p.freqHz);
    const liveEndFreq = Math.max(200, Math.min(960, liveFreq * endRatio));

    const t = ctx.currentTime;
    const osc = ctx.createOscillator();
    const filter = ctx.createBiquadFilter();
    const gain = ctx.createGain();

    osc.type = 'sine';
    osc.frequency.setValueAtTime(liveFreq, t);
    osc.frequency.exponentialRampToValueAtTime(liveEndFreq, t + p.durationSec);

    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(Math.max(450, Math.min(1600, ba.lowPassWarmthHz)), t);
    filter.Q.setValueAtTime(0.5, t);

    const peak = Math.max(0.0005, Math.min(0.055, p.gain) * effectiveVoiceVol);
    gain.gain.setValueAtTime(0.0001, t);
    gain.gain.linearRampToValueAtTime(peak, t + 0.006);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + p.durationSec);

    osc.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);
    osc.start(t);
    osc.stop(t + p.durationSec + 0.008);
  }

  public playKeyClick(charCode = 65): void {
    const ba = miConfigRef.current.bodyAudio;
    const effectiveMaster = ba.muted || this.muted ? 0 : this.masterVolume * ba.masterVolume;
    if (!this.enabled || effectiveMaster <= 0.001) return;
    const ctx = this.ensureContext();
    if (!ctx) return;

    const p = computeKeyClickParams(charCode);
    const t = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();

    osc.type = 'sine';
    osc.frequency.setValueAtTime(p.freqHz, t);
    osc.frequency.exponentialRampToValueAtTime(p.endFreqHz, t + p.durationSec);

    const peak = Math.max(0.0004, p.gain * effectiveMaster);
    gain.gain.setValueAtTime(0.0001, t);
    gain.gain.linearRampToValueAtTime(peak, t + 0.002);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + p.durationSec);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(t);
    osc.stop(t + p.durationSec + 0.006);
  }
}

export const miVoiceBlips = new MiVoiceBlipsEngine();
