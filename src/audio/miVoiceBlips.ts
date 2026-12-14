import type { CompanionMood, VoicePitchOption } from '../types.ts';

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

  public playVoiceBlip(mood: CompanionMood, charCode: number): void {
    if (!this.enabled || this.muted || this.masterVolume <= 0.001) return;
    const nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (nowMs - this.lastBlipAt < 52) return;
    this.lastBlipAt = nowMs;

    const ctx = this.ensureContext();
    if (!ctx) return;

    const p = computeVoiceBlipParams(mood, charCode, this.voicePitch);
    const t = ctx.currentTime;
    const osc = ctx.createOscillator();
    const filter = ctx.createBiquadFilter();
    const gain = ctx.createGain();

    osc.type = 'sine';
    osc.frequency.setValueAtTime(p.freqHz, t);
    osc.frequency.exponentialRampToValueAtTime(p.endFreqHz, t + p.durationSec);

    // 850Hz low-pass keeps every vocal blip warm, airy, and paper-soft
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(850, t);
    filter.Q.setValueAtTime(0.5, t);

    const peak = Math.max(0.0005, Math.min(0.045, p.gain) * this.masterVolume);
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
    if (!this.enabled || this.muted || this.masterVolume <= 0.001) return;
    const ctx = this.ensureContext();
    if (!ctx) return;

    const p = computeKeyClickParams(charCode);
    const t = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();

    osc.type = 'sine';
    osc.frequency.setValueAtTime(p.freqHz, t);
    osc.frequency.exponentialRampToValueAtTime(p.endFreqHz, t + p.durationSec);

    const peak = Math.max(0.0004, p.gain * this.masterVolume);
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
