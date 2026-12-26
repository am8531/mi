import type { CompanionMood, VoicePitchOption } from '../types.ts';
import { miConfigRef } from '../config/miTuneConfig';

export type VoiceBlipContour = 'rise' | 'fall' | 'flat' | 'arc' | 'bounce';

export interface VoiceBlipParams {
  freqHz: number;
  endFreqHz: number;
  midFreqHz: number;
  durationSec: number;
  attackSec: number;
  waveform: OscillatorType;
  gain: number;
  /** Subtle 2nd-harmonic shimmer mixed gently for bright/playful/sparkly feelings (0..0.18). */
  harmonicMix: number;
  /** Relative low-pass filter openness multiplier (darker when sleepy/sad, brighter when joyful/surprised). */
  filterCutoffMul: number;
  /** Expressive pitch envelope contour shape. */
  contour: VoiceBlipContour;
  /** Recommended minimum gap between blips (ms) matching emotional speaking tempo. */
  minGapMs: number;
}

export interface KeyClickParams {
  freqHz: number;
  endFreqHz: number;
  durationSec: number;
  gain: number;
}

export const VOICE_BASE_REGISTER_HZ = 610;

const VOICE_PITCH_MULTIPLIER: Record<VoicePitchOption, number> = {
  low: 0.92,
  warm: 1.0,
  bright: 1.08,
};

/**
 * Higher-pitched, delicate, emotion-diverse vocal blip calculator for Project Carousel Yumi.
 * - Pure soft 'sine' fundamental centered around ~610Hz (565–655Hz) with subtle airy harmonic
 *   shimmer ONLY on bright/joyful/playful feelings — sweet & expressive, never harsh 8-bit!
 * - Distinct pitch contours, attack/decay envelopes, harmonic warmth, filter openness, and cadence
 *   across every emotional state (happy, giddy, surprised, curious, sad/lonely, sleepy/dreamy,
 *   annoyed/pouty, smug/playful, shy/flustered, tender/cozy, confused).
 */
export function computeVoiceBlipParams(
  mood: CompanionMood,
  charCode: number,
  voicePitch: VoicePitchOption = 'warm',
  expressionHint?: string | null,
): VoiceBlipParams {
  const pitchMult = VOICE_PITCH_MULTIPLIER[voicePitch] ?? 1.0;
  // Deterministic per-character variation bounded to ±45Hz around the brighter 610Hz register
  const charHash = (((Math.abs(charCode) % 13) - 6) / 6) * 45;

  const baseHz = VOICE_BASE_REGISTER_HZ;
  let moodOffsetHz = 0;
  let midMult = 1.02;
  let endMult = 1.03;
  let durationSec = 0.042;
  let attackSec = 0.005;
  const waveform: OscillatorType = 'sine';
  let gain = 0.044;
  let harmonicMix = 0.04;
  let filterCutoffMul = 1.0;
  let contour: VoiceBlipContour = 'flat';
  let minGapMs = 50;

  switch (mood) {
    case 'happy':
      moodOffsetHz = 78;
      midMult = 1.07;
      endMult = 1.11;
      durationSec = 0.044;
      attackSec = 0.004;
      gain = 0.046;
      harmonicMix = 0.12;
      filterCutoffMul = 1.22;
      contour = 'rise';
      minGapMs = 46;
      break;
    case 'surprised':
      moodOffsetHz = 130;
      midMult = 1.14;
      endMult = 1.19;
      durationSec = 0.036;
      attackSec = 0.003;
      gain = 0.047;
      harmonicMix = 0.14;
      filterCutoffMul = 1.32;
      contour = 'rise';
      minGapMs = 40;
      break;
    case 'curious':
      moodOffsetHz = 32;
      midMult = 1.04;
      endMult = 1.12;
      durationSec = 0.045;
      attackSec = 0.005;
      gain = 0.044;
      harmonicMix = 0.06;
      filterCutoffMul = 1.08;
      contour = 'rise';
      minGapMs = 48;
      break;
    case 'sad':
      moodOffsetHz = -88;
      midMult = 0.96;
      endMult = 0.87;
      durationSec = 0.062;
      attackSec = 0.011;
      gain = 0.036;
      harmonicMix = 0.0;
      filterCutoffMul = 0.72;
      contour = 'fall';
      minGapMs = 66;
      break;
    case 'sleepy':
      moodOffsetHz = -108;
      midMult = 0.97;
      endMult = 0.89;
      durationSec = 0.068;
      attackSec = 0.014;
      gain = 0.033;
      harmonicMix = 0.0;
      filterCutoffMul = 0.64;
      contour = 'fall';
      minGapMs = 74;
      break;
    case 'annoyed':
      moodOffsetHz = -28;
      midMult = 0.94;
      endMult = 0.85;
      durationSec = 0.028;
      attackSec = 0.003;
      gain = 0.045;
      harmonicMix = 0.08;
      filterCutoffMul = 0.95;
      contour = 'fall';
      minGapMs = 40;
      break;
    case 'smug':
      moodOffsetHz = 42;
      midMult = 1.11;
      endMult = 1.05;
      durationSec = 0.039;
      attackSec = 0.004;
      gain = 0.045;
      harmonicMix = 0.11;
      filterCutoffMul = 1.14;
      contour = 'bounce';
      minGapMs = 44;
      break;
    case 'confused':
      moodOffsetHz = 12;
      midMult = 0.96;
      endMult = 1.08;
      durationSec = 0.047;
      attackSec = 0.006;
      gain = 0.042;
      harmonicMix = 0.04;
      filterCutoffMul = 1.02;
      contour = 'arc';
      minGapMs = 52;
      break;
    case 'focused':
    case 'neutral':
    default:
      moodOffsetHz = 0;
      midMult = 1.02;
      endMult = 1.025;
      durationSec = 0.041;
      attackSec = 0.005;
      gain = 0.042;
      harmonicMix = 0.03;
      filterCutoffMul = 1.0;
      contour = 'flat';
      minGapMs = 50;
      break;
  }

  // Fine-grained expression shading matching all 39 expression families!
  const hint = (expressionHint || '').trim().toLowerCase();
  if (hint) {
    if (
      hint.includes('giddy') ||
      hint.includes('beaming') ||
      hint.includes('sparkle') ||
      hint.includes('awe') ||
      hint.includes('eureka') ||
      hint.includes('giggling')
    ) {
      moodOffsetHz = 118;
      midMult = 1.10;
      endMult = 1.16;
      durationSec = 0.042;
      attackSec = 0.003;
      gain = 0.048;
      harmonicMix = 0.16;
      filterCutoffMul = 1.32;
      contour = 'bounce';
      minGapMs = 38;
    } else if (
      hint.includes('huffy') ||
      hint.includes('pout') ||
      hint.includes('tsundere') ||
      hint.includes('sulky') ||
      hint.includes('gloomy')
    ) {
      moodOffsetHz = -24;
      midMult = 0.93;
      endMult = 0.84;
      durationSec = 0.025;
      attackSec = 0.003;
      gain = 0.045;
      harmonicMix = 0.08;
      filterCutoffMul = 0.92;
      contour = 'fall';
      minGapMs = 38;
    } else if (
      hint.includes('sleepy') ||
      hint.includes('dream') ||
      hint.includes('zen') ||
      hint.includes('spacing')
    ) {
      moodOffsetHz = -112;
      midMult = 0.97;
      endMult = 0.88;
      durationSec = 0.070;
      attackSec = 0.015;
      gain = 0.031;
      harmonicMix = 0.0;
      filterCutoffMul = 0.62;
      contour = 'fall';
      minGapMs = 76;
    } else if (hint.includes('wistful') || hint.includes('lonely') || hint.includes('teary')) {
      moodOffsetHz = -78;
      midMult = 0.97;
      endMult = 0.88;
      durationSec = 0.060;
      attackSec = 0.011;
      gain = 0.035;
      harmonicMix = 0.02;
      filterCutoffMul = 0.74;
      contour = 'fall';
      minGapMs = 64;
    } else if (
      hint.includes('shy') ||
      hint.includes('fluster') ||
      hint.includes('embarrass') ||
      hint.includes('awkward') ||
      hint.includes('bashful')
    ) {
      moodOffsetHz = 62;
      midMult = 1.07;
      endMult = 1.04;
      durationSec = 0.040;
      attackSec = 0.007;
      gain = 0.034;
      harmonicMix = 0.05;
      filterCutoffMul = 1.06;
      contour = 'arc';
      minGapMs = 54;
    } else if (
      hint.includes('smug') ||
      hint.includes('playful') ||
      hint.includes('teasing') ||
      hint.includes('cheeky') ||
      hint.includes('scheming') ||
      hint.includes('proud')
    ) {
      moodOffsetHz = 52;
      midMult = 1.12;
      endMult = 1.07;
      durationSec = 0.037;
      attackSec = 0.004;
      gain = 0.046;
      harmonicMix = 0.13;
      filterCutoffMul = 1.18;
      contour = 'bounce';
      minGapMs = 42;
    } else if (hint.includes('tender') || hint.includes('cozy') || hint.includes('soft_content') || hint.includes('adore')) {
      moodOffsetHz = 24;
      midMult = 1.04;
      endMult = 1.05;
      durationSec = 0.050;
      attackSec = 0.008;
      gain = 0.040;
      harmonicMix = 0.05;
      filterCutoffMul = 0.94;
      contour = 'arc';
      minGapMs = 56;
    } else if (hint.includes('startled') || hint.includes('gasp') || hint.includes('dizzy')) {
      moodOffsetHz = 142;
      midMult = 1.16;
      endMult = 1.21;
      durationSec = 0.032;
      attackSec = 0.002;
      gain = 0.048;
      harmonicMix = 0.15;
      filterCutoffMul = 1.38;
      contour = 'rise';
      minGapMs = 36;
    }
  }

  // Punctuation prosody inflection: rising contour on '?', crisp joyful pop on '!', soft drop on '.'
  if (charCode === 63) {
    moodOffsetHz += 44;
    midMult = Math.max(midMult, 1.09);
    endMult = Math.max(endMult, 1.24);
    contour = 'rise';
    harmonicMix = Math.max(harmonicMix, 0.1);
    filterCutoffMul *= 1.12;
  } else if (charCode === 33) {
    moodOffsetHz += 62;
    midMult = Math.max(midMult, 1.12);
    endMult = Math.max(endMult, 1.15);
    gain = Math.min(0.052, gain * 1.08);
    harmonicMix = Math.max(harmonicMix, 0.14);
    contour = 'bounce';
    durationSec = Math.max(0.03, durationSec * 0.9);
  }

  const registerHz = Math.max(545, Math.min(675, baseHz + charHash));
  const freqHz = Math.max(420, Math.min(860, (registerHz + moodOffsetHz) * pitchMult));
  const midFreqHz = Math.max(390, Math.min(980, freqHz * midMult));
  const endFreqHz = Math.max(360, Math.min(1040, freqHz * endMult));

  return {
    freqHz,
    midFreqHz,
    endFreqHz,
    durationSec,
    attackSec,
    waveform,
    gain,
    harmonicMix,
    filterCutoffMul,
    contour,
    minGapMs,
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

    const p = computeVoiceBlipParams(mood, charCode, this.voicePitch, expressionHint);
    const nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (nowMs - this.lastBlipAt < p.minGapMs) return;
    this.lastBlipAt = nowMs;

    const ctx = this.ensureContext();
    if (!ctx) return;

    // Apply live pitch register, variance, and low-pass warmth overrides from Deep Control Center
    const baseRatio = ba.baseVoicePitchHz / VOICE_BASE_REGISTER_HZ;
    const jitterRatio = ba.pitchVarianceHz / 45;
    const defaultJitter = (((Math.abs(charCode) % 13) - 6) / 6) * 45;
    const extraJitter = defaultJitter * (jitterRatio - 1) * 0.55;
    const liveFreq = Math.max(300, Math.min(1100, p.freqHz * baseRatio + extraJitter));
    const midRatio = p.midFreqHz / Math.max(1, p.freqHz);
    const endRatio = p.endFreqHz / Math.max(1, p.freqHz);
    const liveMidFreq = Math.max(280, Math.min(1250, liveFreq * midRatio));
    const liveEndFreq = Math.max(260, Math.min(1320, liveFreq * endRatio));

    const t = ctx.currentTime;
    const osc = ctx.createOscillator();
    const filter = ctx.createBiquadFilter();
    const gain = ctx.createGain();

    osc.type = 'sine';
    osc.frequency.setValueAtTime(liveFreq, t);
    if (p.contour === 'bounce' || p.contour === 'arc') {
      osc.frequency.exponentialRampToValueAtTime(liveMidFreq, t + p.durationSec * 0.45);
      osc.frequency.exponentialRampToValueAtTime(liveEndFreq, t + p.durationSec);
    } else {
      osc.frequency.exponentialRampToValueAtTime(liveEndFreq, t + p.durationSec);
    }

    filter.type = 'lowpass';
    const liveCutoff = Math.max(
      480,
      Math.min(2400, ba.lowPassWarmthHz * p.filterCutoffMul),
    );
    filter.frequency.setValueAtTime(liveCutoff, t);
    filter.Q.setValueAtTime(0.55, t);

    const peak = Math.max(0.0005, Math.min(0.056, p.gain) * effectiveVoiceVol);
    gain.gain.setValueAtTime(0.0001, t);
    gain.gain.linearRampToValueAtTime(peak, t + p.attackSec);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + p.durationSec);

    osc.connect(filter);

    // Subtle airy 2nd-harmonic shimmer ONLY for cheerful/playful/curious/surprised feelings
    if (p.harmonicMix > 0.01) {
      const overtone = ctx.createOscillator();
      const overGain = ctx.createGain();
      overtone.type = 'sine';
      overtone.frequency.setValueAtTime(liveFreq * 2.0, t);
      overtone.frequency.exponentialRampToValueAtTime(liveEndFreq * 2.0, t + p.durationSec);
      overGain.gain.setValueAtTime(p.harmonicMix, t);
      overtone.connect(overGain);
      overGain.connect(filter);
      overtone.start(t);
      overtone.stop(t + p.durationSec + 0.01);
    }

    filter.connect(gain);
    gain.connect(ctx.destination);
    osc.start(t);
    osc.stop(t + p.durationSec + 0.01);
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
