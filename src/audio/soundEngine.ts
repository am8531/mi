import type { CompanionMood, VoicePitchOption } from '../types';
import { miVoiceBlips } from './miVoiceBlips';
import { miConfigRef } from '../config/miTuneConfig';

/**
 * 100% Procedural Web Audio API Foley & Voice Synth Engine.
 * Zero external audio files. Unlocks cleanly on first user gesture.
 */
class SoundEngine {
  private ctx: AudioContext | null = null;
  private muted = false;
  private masterVolume = 0.85;
  private voicePitch: VoicePitchOption = 'warm';
  private musicBoxTimer: number | null = null;
  private musicBoxNoteIndex = 0;
  private carouselWaltzTimer: number | null = null;
  private carouselWaltzActive = false;
  private ambientMusicEnabled = true;
  private pianoTimer: number | null = null;
  private pianoStep = 0;
  private lastScratchAt = 0;
  private noiseBuffer: AudioBuffer | null = null;

  public setMuted(muted: boolean): void {
    this.muted = muted;
    miVoiceBlips.setMuted(muted);
    if (muted) {
      this.stopMusicBox();
      this.stopCarouselWaltz();
      this.stopAmbientPiano();
    } else if (this.ambientMusicEnabled && this.ctx?.state === 'running') {
      this.startAmbientPiano();
    }
  }

  public setVoiceBlipsEnabled(enabled: boolean): void {
    miVoiceBlips.setEnabled(enabled);
  }

  public setAmbientMusicEnabled(enabled: boolean): void {
    this.ambientMusicEnabled = enabled;
    if (!enabled) {
      this.stopAmbientPiano();
    } else if (!this.muted && this.ctx?.state === 'running') {
      this.startAmbientPiano();
    }
  }

  public setMasterVolume(vol: number): void {
    this.masterVolume = Math.max(0, Math.min(1, vol));
    miVoiceBlips.setMasterVolume(this.masterVolume);
  }

  public setVoicePitch(pitch: VoicePitchOption): void {
    this.voicePitch = pitch;
    miVoiceBlips.setVoicePitch(pitch);
  }

  public isMuted(): boolean {
    return this.muted;
  }

  private gainScale(): number {
    const ba = miConfigRef.current.bodyAudio;
    if (this.muted || ba.muted) return 0;
    return this.masterVolume * ba.masterVolume;
  }

  private pitchMultiplier(): number {
    if (this.voicePitch === 'low') return 0.86;
    if (this.voicePitch === 'bright') return 1.16;
    return 1.0;
  }

  public unlock(): void {
    if (typeof window === 'undefined') return;
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext })
        .webkitAudioContext;
    if (!AudioCtx) return;

    if (!this.ctx) {
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === 'suspended') {
      this.ctx
        .resume()
        .then(() => {
          if (this.ambientMusicEnabled && !this.muted) {
            this.startAmbientPiano();
          }
        })
        .catch(() => {
          /* ignore autoplay rejection until next gesture */
        });
    } else if (this.ctx.state === 'running' && this.ambientMusicEnabled && !this.muted) {
      this.startAmbientPiano();
    }
  }

  private getContext(): AudioContext | null {
    if (this.muted || miConfigRef.current.bodyAudio.muted) return null;
    if (!this.ctx) {
      this.unlock();
    }
    if (!this.ctx || this.ctx.state !== 'running') return null;
    return this.ctx;
  }

  private getNoiseBuffer(ctx: AudioContext): AudioBuffer {
    if (this.noiseBuffer && this.noiseBuffer.sampleRate === ctx.sampleRate) {
      return this.noiseBuffer;
    }
    const len = Math.floor(ctx.sampleRate * 0.4);
    const buffer = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < len; i++) {
      data[i] = Math.random() * 2 - 1;
    }
    this.noiseBuffer = buffer;
    return buffer;
  }

  /** Soft mood-modulated vocal synth blip delegated to miVoiceBlips */
  public playVoiceBlip(
    mood: CompanionMood,
    charCode: number,
    expressionHint?: string | null,
  ): void {
    miVoiceBlips.playVoiceBlip(mood, charCode, expressionHint);
  }

  /** Soft stone block landing thud */
  public playBlockThud(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(165, now);
    osc.frequency.exponentialRampToValueAtTime(62, now + 0.085);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.085 * this.gainScale(), now + 0.005);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.095);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.11);
  }

  /** Playful cartoon head-bonk boing when a falling stone block taps Mi */
  public playBonkBoing(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(340, now);
    osc.frequency.exponentialRampToValueAtTime(190, now + 0.07);
    osc.frequency.exponentialRampToValueAtTime(480, now + 0.17);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.09 * this.gainScale(), now + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.21);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.23);
  }

  /** Gentle felt-tip pen scratching noise while user or AI draws */
  public playPenScratch(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const nowMs = performance.now();
    if (nowMs - this.lastScratchAt < 48) return;
    this.lastScratchAt = nowMs;

    const now = ctx.currentTime;
    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);

    const bandpass = ctx.createBiquadFilter();
    bandpass.type = 'bandpass';
    bandpass.frequency.setValueAtTime(2100 + Math.random() * 900, now);
    bandpass.Q.setValueAtTime(2.6, now);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.032 * this.gainScale(), now + 0.01);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.06);

    src.connect(bandpass);
    bandpass.connect(gain);
    gain.connect(ctx.destination);

    src.start(now, Math.random() * 0.25, 0.065);
  }

  /** Grounded felt/snow footstep tap scaled by carried weight (0 = light, 0.85 = heavy block) */
  public playFootstep(weight = 0): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const w = Math.max(0, Math.min(1, weight));
    const scale = this.gainScale() * miConfigRef.current.bodyAudio.footstepVolume * (1 + w * 0.55);
    if (scale <= 0.001) return;

    // Grounded body-mass low thump (deeper & slightly fuller when carrying heavy blocks/ball/lantern)
    const osc = ctx.createOscillator();
    const oscGain = ctx.createGain();
    osc.type = 'sine';
    const startHz = 112 - w * 24 + Math.random() * 14;
    osc.frequency.setValueAtTime(startHz, now);
    osc.frequency.exponentialRampToValueAtTime(52 - w * 10, now + 0.044 + w * 0.015);

    oscGain.gain.setValueAtTime(0.0001, now);
    oscGain.gain.linearRampToValueAtTime((0.026 + w * 0.018) * scale, now + 0.005);
    oscGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.048 + w * 0.02);

    osc.connect(oscGain);
    oscGain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.075);

    // Whisper-soft low-pass snow/paper crunch
    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);
    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(520 - w * 110, now);
    const noiseGain = ctx.createGain();
    noiseGain.gain.setValueAtTime(0.0001, now);
    noiseGain.gain.linearRampToValueAtTime((0.014 + w * 0.008) * scale, now + 0.004);
    noiseGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.04);

    src.connect(lp);
    lp.connect(noiseGain);
    noiseGain.connect(ctx.destination);
    src.start(now, Math.random() * 0.25, 0.048);
  }

  /** Tactile soft heave/thump when Yumi squats and lifts a heavy 3D block, ball, or lantern */
  public playLiftHeave(weight = 0.6): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const w = Math.max(0.2, Math.min(1, weight));
    const scale = this.gainScale();
    if (scale <= 0.001) return;

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(110 - w * 25, now);
    osc.frequency.exponentialRampToValueAtTime(175 - w * 20, now + 0.09);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.055 * w * scale, now + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.13);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.15);
  }

  /** Crisp paper crinkle & pop when spawning a custom standee or folding paper plane */
  public playPaperPop(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;

    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);
    const hp = ctx.createBiquadFilter();
    hp.type = 'bandpass';
    hp.frequency.setValueAtTime(3200, now);
    hp.Q.setValueAtTime(1.2, now);

    const noiseGain = ctx.createGain();
    noiseGain.gain.setValueAtTime(0.0001, now);
    noiseGain.gain.linearRampToValueAtTime(0.085 * this.gainScale(), now + 0.012);
    noiseGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.11);

    src.connect(hp);
    hp.connect(noiseGain);
    noiseGain.connect(ctx.destination);
    src.start(now, 0, 0.12);

    // Subtle tonal pop
    const osc = ctx.createOscillator();
    const popGain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(290, now);
    osc.frequency.exponentialRampToValueAtTime(620, now + 0.055);
    popGain.gain.setValueAtTime(0.0001, now);
    popGain.gain.linearRampToValueAtTime(0.06 * this.gainScale(), now + 0.008);
    popGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.08);

    osc.connect(popGain);
    popGain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.09);
  }

  /** Wooden clatter sequence for rolling the ink dice */
  public playDiceClatter(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const offsets = [0, 0.07, 0.16, 0.27, 0.4];
    offsets.forEach((delay, idx) => {
      const now = ctx.currentTime + delay;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'triangle';
      const pitch = 520 + (idx % 3) * 140 + Math.random() * 80;
      osc.frequency.setValueAtTime(pitch, now);
      osc.frequency.exponentialRampToValueAtTime(pitch * 0.55, now + 0.035);

      const amp = 0.07 * Math.pow(0.8, idx) * this.gainScale();
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(amp, now + 0.004);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.045);

      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.05);
    });
  }

  /** Soft ceramic chime / sip for teacup or ball bounce */
  public playSoftChime(pitch = 660): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(pitch, now);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.055 * this.gainScale(), now + 0.01);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.35);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.38);
  }

  /** Resonant brass hand-bell shimmer with warm harmonic overtone */
  public playBellChime(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const partials = [
      { f: 1046.5, amp: 0.065, dur: 0.95 },
      { f: 2093.0, amp: 0.028, dur: 0.55 },
      { f: 3145.0, amp: 0.014, dur: 0.32 },
    ];
    for (const p of partials) {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(p.f, now);
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(p.amp * this.gainScale(), now + 0.008);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + p.dur);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now);
      osc.stop(now + p.dur + 0.04);
    }
  }

  /** Soft airy wind breeze rush for blossom tree shake & pinwheel gust */
  public playWindWhoosh(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);

    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(420, now);
    filter.frequency.exponentialRampToValueAtTime(1150, now + 0.14);
    filter.frequency.exponentialRampToValueAtTime(360, now + 0.36);
    filter.Q.setValueAtTime(1.8, now);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.075 * this.gainScale(), now + 0.08);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.38);

    src.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);
    src.start(now, 0, 0.39);
  }

  /** Gentle bubbling water droplets for the potting bench watering can */
  public playWaterSplash(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const notes = [520, 680, 840, 960];
    notes.forEach((f, idx) => {
      const now = ctx.currentTime + idx * 0.055;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(f, now);
      osc.frequency.exponentialRampToValueAtTime(f * 1.38, now + 0.065);
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.045 * this.gainScale(), now + 0.01);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.09);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.1);
    });
  }

  /** Crystal pentatonic glass chime for stone-wall fairy-light jars */
  public playFairyJarChime(index: number): void {
    const scale = [587.33, 659.25, 783.99, 880.0, 1046.5, 1174.66];
    this.playSoftChime(scale[Math.abs(index) % scale.length]);
  }

  /** Playful ascending two-note marimba chirp for petting Pip or bouncing toadstools */
  public playGiggleBoop(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    [523.25, 698.46].forEach((freq, idx) => {
      const now = ctx.currentTime + idx * 0.07;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'triangle';
      const pitched = freq * this.pitchMultiplier();
      osc.frequency.setValueAtTime(pitched, now);
      osc.frequency.exponentialRampToValueAtTime(pitched * 1.08, now + 0.08);
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.055 * this.gainScale(), now + 0.01);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.12);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.14);
    });
  }

  /** Warm 4-string acoustic ukulele Cmaj7/Fmaj7 strum */
  public playUkuleleStrum(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const chords = [
      [392.0, 261.63, 329.63, 493.88], // Cmaj7
      [440.0, 261.63, 349.23, 523.25], // Fmaj7
      [392.0, 293.66, 392.0, 493.88],  // G6
    ];
    const chord = chords[Math.floor(Math.random() * chords.length)];
    chord.forEach((freq, idx) => {
      const now = ctx.currentTime + idx * 0.032;
      const osc = ctx.createOscillator();
      const body = ctx.createOscillator();
      const filter = ctx.createBiquadFilter();
      const gain = ctx.createGain();

      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, now);
      body.type = 'sine';
      body.frequency.setValueAtTime(freq * 2, now);

      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(1900, now);
      filter.frequency.exponentialRampToValueAtTime(680, now + 0.42);

      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.055 * this.gainScale(), now + 0.008);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.52);

      const bodyGain = ctx.createGain();
      bodyGain.gain.value = 0.22;

      osc.connect(filter);
      body.connect(bodyGain);
      bodyGain.connect(filter);
      filter.connect(gain);
      gain.connect(ctx.destination);

      osc.start(now);
      body.start(now);
      osc.stop(now + 0.56);
      body.stop(now + 0.56);
    });
  }

  /** Shimmering ascending soap-bubble pop cascade */
  public playBubblePop(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    [0, 0.075, 0.16].forEach((offset, idx) => {
      const now = ctx.currentTime + offset;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      const base = 440 + idx * 145 + Math.random() * 60;
      osc.type = 'sine';
      osc.frequency.setValueAtTime(base, now);
      osc.frequency.exponentialRampToValueAtTime(base * 2.1, now + 0.065);
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.045 * this.gainScale(), now + 0.008);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.075);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.085);
    });
  }

  /** Crisp vintage mechanical rangefinder shutter click */
  public playShutterClick(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;

    [0, 0.055].forEach((delay, idx) => {
      const t = now + delay;
      const src = ctx.createBufferSource();
      src.buffer = this.getNoiseBuffer(ctx);
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(idx === 0 ? 3600 : 2400, t);
      bp.Q.setValueAtTime(2.2, t);
      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.linearRampToValueAtTime(
        (idx === 0 ? 0.11 : 0.075) * this.gainScale(),
        t + 0.004,
      );
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.042);
      src.connect(bp);
      bp.connect(gain);
      gain.connect(ctx.destination);
      src.start(t, 0.02 * idx, 0.05);
    });

    // Subtle film advance chime
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(1180, now + 0.09);
    g.gain.setValueAtTime(0.0001, now + 0.09);
    g.gain.linearRampToValueAtTime(0.025 * this.gainScale(), now + 0.1);
    g.gain.exponentialRampToValueAtTime(0.0001, now + 0.24);
    osc.connect(g);
    g.connect(ctx.destination);
    osc.start(now + 0.09);
    osc.stop(now + 0.26);
  }

  /** Cascading hollow brass pentatonic wind chimes */
  public playWindChimes(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const notes = [880, 1046.5, 1318.5, 1567.98, 1760, 2093];
    notes.forEach((f, idx) => {
      const now = ctx.currentTime + idx * 0.085 + Math.random() * 0.02;
      const osc = ctx.createOscillator();
      const ov = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(f, now);
      ov.type = 'sine';
      ov.frequency.setValueAtTime(f * 2.756, now);

      const ovGain = ctx.createGain();
      ovGain.gain.value = 0.18;

      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.036 * this.gainScale(), now + 0.008);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.95);

      osc.connect(gain);
      ov.connect(ovGain);
      ovGain.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now);
      ov.start(now);
      osc.stop(now + 1.0);
      ov.stop(now + 0.35);
    });
  }

  /** Bittersweet slow 3/4 celesta music-box lullaby (Video 2 mesmerizing color-bloom moment) */
  public startMusicBox(durationMs = 14000): void {
    this.stopMusicBox();
    if (this.muted) return;

    // Tender wistful A-minor -> Fmaj7 -> Cmaj7 -> E7 lullaby waltz
    const melody = [
      659.25, 880.0, 783.99,
      659.25, 523.25, 659.25,
      587.33, 698.46, 659.25,
      523.25, 440.0, 523.25,
      659.25, 783.99, 1046.5,
      987.77, 880.0, 659.25,
      587.33, 523.25, 493.88,
      440.0, 523.25, 659.25,
    ];
    this.musicBoxNoteIndex = 0;

    const playNote = () => {
      const ctx = this.getContext();
      if (!ctx) return;
      const freq = melody[this.musicBoxNoteIndex % melody.length];
      this.musicBoxNoteIndex++;
      const now = ctx.currentTime;

      const osc = ctx.createOscillator();
      const bell = ctx.createOscillator();
      const gain = ctx.createGain();
      const bellGain = ctx.createGain();

      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, now);

      bell.type = 'sine';
      bell.frequency.setValueAtTime(freq * 3.005, now);

      const boxGain = this.gainScale() * miConfigRef.current.bodyAudio.carouselMusicVolume;
      if (boxGain <= 0.001) return;
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.052 * boxGain, now + 0.008);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 1.15);

      bellGain.gain.setValueAtTime(0.0001, now);
      bellGain.gain.linearRampToValueAtTime(0.011 * boxGain, now + 0.005);
      bellGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.24);

      osc.connect(gain);
      bell.connect(bellGain);
      gain.connect(ctx.destination);
      bellGain.connect(ctx.destination);

      osc.start(now);
      bell.start(now);
      osc.stop(now + 1.2);
      bell.stop(now + 0.26);
    };

    playNote();
    const startAt = Date.now();
    this.musicBoxTimer = window.setInterval(() => {
      if (this.muted || Date.now() - startAt > durationMs) {
        this.stopMusicBox();
        return;
      }
      playNote();
    }, 540);
  }

  public stopMusicBox(): void {
    if (this.musicBoxTimer !== null) {
      clearInterval(this.musicBoxTimer);
      this.musicBoxTimer = null;
    }
  }

  /** Soft ratchet click while Mi winds the carousel music box crank */
  public playCrankClick(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    const base = 980 + Math.random() * 160;
    osc.frequency.setValueAtTime(base, now);
    osc.frequency.exponentialRampToValueAtTime(base * 0.45, now + 0.028);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.042 * this.gainScale(), now + 0.003);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.032);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.036);
  }

  /** Airy whoosh when Mi swings her butterfly net */
  public playNetSwish(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(680, now);
    bp.frequency.exponentialRampToValueAtTime(1950, now + 0.09);
    bp.frequency.exponentialRampToValueAtTime(520, now + 0.22);
    bp.Q.setValueAtTime(2.0, now);
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.068 * this.gainScale(), now + 0.04);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.24);
    src.connect(bp);
    bp.connect(gain);
    gain.connect(ctx.destination);
    src.start(now, 0, 0.25);
  }

  /**
   * Project Carousel Ep 6 ("until it stops") & Ep 7 ("somewhere") — Authentic `Music Carousel 01`
   * nostalgic miniature European fairground 3/4 waltz (F Major / D Minor) with warm detuned wooden
   * calliope organ pipes + delicate steel-comb music-box tines, true 3/4 oom-pah-pah bass/chords,
   * and realistic mechanical spring slowdown & wistful pitch flattening in the final 30%!
   */
  public startCarouselWaltz(
    durationMs = 35000,
    onProgress?: (energy: number) => void,
    onComplete?: () => void,
  ): void {
    this.stopCarouselWaltz();
    this.stopMusicBox();

    // 16-bar (48-beat) nostalgic 3/4 merry-go-round carousel waltz in F Major / D Minor
    // Each beat holds: { mel: melody Hz (0 = hold), bass?: beat-1 pipe bass Hz, chord?: beat-2/3 oom-pah-pah }
    const waltzBars: ReadonlyArray<{ mel: number; bass?: number; chord?: readonly number[] }> = [
      // Bar 1: F major
      { mel: 523.25, bass: 174.61 },                  // C5 / F3
      { mel: 440.0, chord: [220.0, 261.63] },         // A4 / A3+C4
      { mel: 349.23, chord: [220.0, 261.63] },        // F4 / A3+C4
      // Bar 2: C7
      { mel: 392.0, bass: 130.81 },                   // G4 / C3
      { mel: 440.0, chord: [196.0, 233.08] },         // A4 / G3+Bb3
      { mel: 466.16, chord: [196.0, 233.08] },        // Bb4 / G3+Bb3
      // Bar 3: Dm
      { mel: 440.0, bass: 146.83 },                   // A4 / D3
      { mel: 349.23, chord: [174.61, 220.0] },        // F4 / F3+A3
      { mel: 293.66, chord: [174.61, 220.0] },        // D4 / F3+A3
      // Bar 4: Am -> C
      { mel: 329.63, bass: 164.81 },                  // E4 / E3
      { mel: 392.0, chord: [196.0, 261.63] },         // G4 / G3+C4
      { mel: 523.25, chord: [196.0, 261.63] },        // C5 / G3+C4
      // Bar 5: Bb major
      { mel: 587.33, bass: 116.54 },                  // D5 / Bb2
      { mel: 523.25, chord: [174.61, 233.08] },       // C5 / F3+Bb3
      { mel: 466.16, chord: [174.61, 233.08] },       // Bb4 / F3+Bb3
      // Bar 6: F major
      { mel: 440.0, bass: 174.61 },                   // A4 / F3
      { mel: 392.0, chord: [220.0, 261.63] },         // G4 / A3+C4
      { mel: 349.23, chord: [220.0, 261.63] },        // F4 / A3+C4
      // Bar 7: Gm7
      { mel: 392.0, bass: 196.0 },                    // G4 / G3
      { mel: 466.16, chord: [233.08, 293.66] },       // Bb4 / Bb3+D4
      { mel: 587.33, chord: [233.08, 293.66] },       // D5 / Bb3+D4
      // Bar 8: C7
      { mel: 523.25, bass: 130.81 },                  // C5 / C3
      { mel: 0, chord: [196.0, 233.08] },             // (hold)
      { mel: 440.0, chord: [196.0, 233.08] },         // A4
      // Bar 9: F major (soaring high nostalgic carousel phrase)
      { mel: 523.25, bass: 174.61 },                  // C5 / F3
      { mel: 698.46, chord: [220.0, 261.63] },        // F5
      { mel: 659.25, chord: [220.0, 261.63] },        // E5
      // Bar 10: F7 / A
      { mel: 587.33, bass: 220.0 },                   // D5 / A3
      { mel: 523.25, chord: [233.08, 261.63] },       // C5
      { mel: 440.0, chord: [233.08, 261.63] },        // A4
      // Bar 11: Bb major
      { mel: 587.33, bass: 116.54 },                  // D5 / Bb2
      { mel: 698.46, chord: [174.61, 233.08] },       // F5
      { mel: 587.33, chord: [174.61, 233.08] },       // D5
      // Bar 12: Bb minor (signature bittersweet fairground turn)
      { mel: 554.37, bass: 116.54 },                  // Db5 / Bb2
      { mel: 523.25, chord: [174.61, 207.65] },       // C5 / F3+Ab3
      { mel: 466.16, chord: [174.61, 207.65] },       // Bb4
      // Bar 13: F/C
      { mel: 440.0, bass: 130.81 },                   // A4 / C3
      { mel: 523.25, chord: [220.0, 261.63] },        // C5
      { mel: 698.46, chord: [220.0, 261.63] },        // F5
      // Bar 14: Dm7
      { mel: 659.25, bass: 146.83 },                  // E5 / D3
      { mel: 587.33, chord: [174.61, 220.0] },        // D5
      { mel: 523.25, chord: [174.61, 220.0] },        // C5
      // Bar 15: Gm7 -> C7
      { mel: 466.16, bass: 196.0 },                   // Bb4 / G3
      { mel: 440.0, chord: [233.08, 261.63] },        // A4
      { mel: 392.0, chord: [196.0, 233.08] },         // G4
      // Bar 16: F resolve
      { mel: 349.23, bass: 174.61 },                  // F4 / F3
      { mel: 0, chord: [220.0, 261.63] },             // (ring)
      { mel: 523.25, chord: [220.0, 261.63] },        // C5 (pickup)
    ];

    this.carouselWaltzActive = true;
    const startAt = Date.now();
    let stepIdx = 0;

    const playCalliopePipe = (
      ctx: AudioContext,
      freq: number,
      amp: number,
      dur: number,
      isMelody: boolean,
    ) => {
      const now = ctx.currentTime;
      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.setValueAtTime(isMelody ? 2100 : 880, now);
      lp.frequency.exponentialRampToValueAtTime(isMelody ? 920 : 420, now + dur);

      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, now);
      env.gain.linearRampToValueAtTime(Math.max(0.0001, amp), now + (isMelody ? 0.012 : 0.018));
      env.gain.exponentialRampToValueAtTime(Math.max(0.0001, amp * 0.42), now + dur * 0.55);
      env.gain.exponentialRampToValueAtTime(0.0001, now + dur);

      // Warm detuned antique wooden carousel pipe pair
      const pipeA = ctx.createOscillator();
      pipeA.type = 'triangle';
      pipeA.frequency.setValueAtTime(freq, now);

      const pipeB = ctx.createOscillator();
      pipeB.type = 'sine';
      pipeB.frequency.setValueAtTime(freq * 1.0022, now); // +3.8 cents vintage carousel warmth

      const mixB = ctx.createGain();
      mixB.gain.value = 0.55;

      pipeA.connect(lp);
      pipeB.connect(mixB);
      mixB.connect(lp);
      lp.connect(env);
      env.connect(ctx.destination);

      pipeA.start(now);
      pipeB.start(now);
      pipeA.stop(now + dur + 0.04);
      pipeB.stop(now + dur + 0.04);

      if (isMelody) {
        // Delicate steel-comb celesta music-box bell shimmer on top of melody
        const tine = ctx.createOscillator();
        const bell = ctx.createOscillator();
        const tineGain = ctx.createGain();
        const bellGain = ctx.createGain();

        tine.type = 'sine';
        tine.frequency.setValueAtTime(freq * 2.0, now);
        bell.type = 'sine';
        bell.frequency.setValueAtTime(freq * 3.004, now);

        tineGain.gain.setValueAtTime(0.0001, now);
        tineGain.gain.linearRampToValueAtTime(Math.max(0.0001, amp * 0.34), now + 0.005);
        tineGain.gain.exponentialRampToValueAtTime(0.0001, now + Math.min(0.65, dur));

        bellGain.gain.setValueAtTime(0.0001, now);
        bellGain.gain.linearRampToValueAtTime(Math.max(0.0001, amp * 0.14), now + 0.004);
        bellGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.18);

        tine.connect(tineGain);
        bell.connect(bellGain);
        tineGain.connect(ctx.destination);
        bellGain.connect(ctx.destination);

        tine.start(now);
        bell.start(now);
        tine.stop(now + Math.min(0.7, dur + 0.04));
        bell.stop(now + 0.21);
      }
    };

    const scheduleNext = () => {
      if (!this.carouselWaltzActive) return;
      const elapsed = Date.now() - startAt;
      if (elapsed >= durationMs) {
        this.carouselWaltzActive = false;
        this.carouselWaltzTimer = null;
        onProgress?.(0);
        onComplete?.();
        return;
      }

      const progress = elapsed / durationMs; // 0 -> 1
      const energy = Math.max(0, 1 - progress);
      onProgress?.(energy);

      // Authentic Ep 6 ("until it stops") mechanical spring slowdown in the final 30%
      const windDown = progress > 0.7 ? (progress - 0.7) / 0.3 : 0; // 0 -> 1
      const pitchBend = 1.0 - windDown * windDown * 0.125; // wistful spring flattening
      const beatMs = Math.round(365 + windDown * windDown * 485);

      const ctx = this.getContext();
      if (ctx) {
        const beat = waltzBars[stepIdx % waltzBars.length];
        const fadeTail = 1.0 - windDown * 0.32;
        const waltzGain = this.gainScale() * miConfigRef.current.bodyAudio.carouselMusicVolume * fadeTail;

        if (waltzGain > 0.001) {
          const isDownbeat = stepIdx % 3 === 0;
          if (beat.bass) {
            playCalliopePipe(ctx, beat.bass * pitchBend, 0.040 * waltzGain, 0.72, false);
          }
          if (beat.chord) {
            for (const cf of beat.chord) {
              playCalliopePipe(ctx, cf * pitchBend, 0.022 * waltzGain, 0.34, false);
            }
          }
          if (beat.mel > 0) {
            playCalliopePipe(
              ctx,
              beat.mel * pitchBend,
              (isDownbeat ? 0.046 : 0.036) * waltzGain,
              isDownbeat ? 0.92 : 0.62,
              true,
            );
          }
        }
      }

      stepIdx++;
      this.carouselWaltzTimer = window.setTimeout(scheduleNext, beatMs);
    };

    scheduleNext();
  }

  public stopCarouselWaltz(): void {
    this.carouselWaltzActive = false;
    if (this.carouselWaltzTimer !== null) {
      clearTimeout(this.carouselWaltzTimer);
      this.carouselWaltzTimer = null;
    }
  }

  /** Gentle soft key-click while typing in the chat bar */
  public playKeyClick(charCode = 65): void {
    miVoiceBlips.playKeyClick(charCode);
  }

  /** Gentle tin-latch click & paper rustle when opening the garden mailbox */
  public playMailboxLatch(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(420, now);
    osc.frequency.exponentialRampToValueAtTime(640, now + 0.06);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.045 * this.gainScale(), now + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.14);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.16);
    this.playPaperPop();
  }

  /**
   * Original Project Carousel Default Ambient BGM — Liminal 3/4 Solo Felt-Piano Waltz in D♭ Major / B♭ Minor
   * Inspired by `@moopy33`'s signature Omori ("White Space" / "A Home For Flowers — Empty") solo felt piano:
   * hushed 3/4 waltz pulse (`D♭3 -> F3/A♭3`, `B♭2 -> F3/A♭3`, `G♭2 -> D♭3/F3`, `A♭2 -> E♭3/A♭3`),
   * fragile singing high-register melody (`F5–E♭5–D♭5`, `A♭5–F5–E♭5`), soft felt hammer transient,
   * and quiet breathing rests between phrases.
   */
  public startAmbientPiano(): void {
    if (this.pianoTimer !== null || this.muted || !this.ambientMusicEnabled) return;

    // 16-bar (48-beat) minimalist 3/4 felt-piano waltz in D♭ Major / B♭ Minor (~87 BPM, 690ms/beat)
    const waltzBeats: ReadonlyArray<{ lh: readonly number[]; rh?: number; amp: number }> = [
      // Bar 1: D♭maj7
      { lh: [138.59], rh: 698.46, amp: 0.024 },           // D♭3 + F5
      { lh: [174.61, 207.65], rh: 622.25, amp: 0.017 },   // F3+A♭3 + E♭5
      { lh: [174.61, 207.65], rh: 554.37, amp: 0.017 },   // F3+A♭3 + D♭5
      // Bar 2: D♭maj7 (floating high note)
      { lh: [138.59], rh: 830.61, amp: 0.023 },           // D♭3 + A♭5
      { lh: [174.61, 207.65], amp: 0.013 },               // F3+A♭3
      { lh: [174.61, 207.65], amp: 0.012 },               // F3+A♭3
      // Bar 3: B♭m7
      { lh: [116.54], rh: 698.46, amp: 0.024 },           // B♭2 + F5
      { lh: [174.61, 207.65], rh: 622.25, amp: 0.017 },   // F3+A♭3 + E♭5
      { lh: [174.61, 207.65], rh: 554.37, amp: 0.016 },   // F3+A♭3 + D♭5
      // Bar 4: B♭m7 (gentle descent)
      { lh: [116.54], rh: 622.25, amp: 0.021 },           // B♭2 + E♭5
      { lh: [174.61, 207.65], rh: 554.37, amp: 0.016 },   // F3+A♭3 + D♭5
      { lh: [174.61, 207.65], rh: 466.16, amp: 0.015 },   // F3+A♭3 + B♭4
      // Bar 5: G♭maj7
      { lh: [92.5], rh: 554.37, amp: 0.023 },             // G♭2 + D♭5
      { lh: [138.59, 174.61], amp: 0.013 },               // D♭3+F3
      { lh: [138.59, 174.61], rh: 523.25, amp: 0.016 },   // D♭3+F3 + C5
      // Bar 6: G♭maj7
      { lh: [92.5], rh: 466.16, amp: 0.021 },             // G♭2 + B♭4
      { lh: [138.59, 174.61], rh: 415.3, amp: 0.015 },    // D♭3+F3 + A♭4
      { lh: [138.59, 174.61], amp: 0.012 },               // D♭3+F3
      // Bar 7: A♭6
      { lh: [103.83], rh: 622.25, amp: 0.022 },           // A♭2 + E♭5
      { lh: [155.56, 207.65], rh: 554.37, amp: 0.016 },   // E♭3+A♭3 + D♭5
      { lh: [155.56, 207.65], rh: 523.25, amp: 0.016 },   // E♭3+A♭3 + C5
      // Bar 8: quiet liminal breathing space
      { lh: [103.83], amp: 0.016 },                       // A♭2
      { lh: [155.56, 207.65], amp: 0.011 },               // E♭3+A♭3
      { lh: [], amp: 0 },                                 // breath of silence
      // Bar 9: D♭maj7 (wistful return, singing higher)
      { lh: [138.59], rh: 830.61, amp: 0.024 },           // D♭3 + A♭5
      { lh: [174.61, 207.65], rh: 698.46, amp: 0.018 },   // F3+A♭3 + F5
      { lh: [207.65, 277.18], rh: 622.25, amp: 0.017 },   // A♭3+D♭4 + E♭5
      // Bar 10: D♭maj7
      { lh: [138.59], rh: 554.37, amp: 0.022 },           // D♭3 + D♭5
      { lh: [174.61, 207.65], rh: 622.25, amp: 0.016 },   // F3+A♭3 + E♭5
      { lh: [174.61, 207.65], rh: 698.46, amp: 0.017 },   // F3+A♭3 + F5
      // Bar 11: B♭m7 (tender peak)
      { lh: [116.54], rh: 830.61, amp: 0.023 },           // B♭2 + A♭5
      { lh: [174.61, 233.08], rh: 739.99, amp: 0.017 },   // F3+B♭3 + G♭5
      { lh: [174.61, 207.65], rh: 698.46, amp: 0.017 },   // F3+A♭3 + F5
      // Bar 12: B♭m7 (lingering sigh)
      { lh: [116.54], rh: 622.25, amp: 0.021 },           // B♭2 + E♭5
      { lh: [174.61, 207.65], amp: 0.013 },               // F3+A♭3
      { lh: [174.61, 207.65], amp: 0.011 },               // F3+A♭3
      // Bar 13: G♭maj7
      { lh: [92.5], rh: 698.46, amp: 0.023 },             // G♭2 + F5
      { lh: [138.59, 233.08], rh: 622.25, amp: 0.017 },   // D♭3+B♭3 + E♭5
      { lh: [138.59, 207.65], rh: 554.37, amp: 0.016 },   // D♭3+A♭3 + D♭5
      // Bar 14: G♭maj7
      { lh: [92.5], rh: 466.16, amp: 0.020 },             // G♭2 + B♭4
      { lh: [138.59, 174.61], rh: 523.25, amp: 0.015 },   // D♭3+F3 + C5
      { lh: [138.59, 174.61], rh: 554.37, amp: 0.016 },   // D♭3+F3 + D♭5
      // Bar 15: A♭7sus4 -> A♭
      { lh: [103.83], rh: 622.25, amp: 0.022 },           // A♭2 + E♭5
      { lh: [155.56, 207.65], rh: 554.37, amp: 0.016 },   // E♭3+A♭3 + D♭5
      { lh: [155.56, 185.0], rh: 523.25, amp: 0.015 },    // E♭3+G♭3 + C5
      // Bar 16: D♭ resolve -> quiet stillness
      { lh: [138.59], rh: 554.37, amp: 0.023 },           // D♭3 + D♭5
      { lh: [174.61, 207.65], amp: 0.012 },               // F3+A♭3
      { lh: [], amp: 0 },                                 // hush before loop
    ];

    const playFeltPianoVoice = (freq: number, amp: number, isMelody: boolean, delaySec = 0) => {
      const ctx = this.getContext();
      if (!ctx || this.musicBoxTimer !== null || this.carouselWaltzActive) return;
      const peak = amp * this.gainScale() * miConfigRef.current.bodyAudio.ambientDroneVolume;
      if (peak <= 0.0001) return;

      const now = ctx.currentTime + delaySec;
      const dur = isMelody ? 2.45 : 2.85;

      const oscMain = ctx.createOscillator();
      const oscDetune = ctx.createOscillator();
      const oscHarm = ctx.createOscillator();
      const filter = ctx.createBiquadFilter();
      const gain = ctx.createGain();
      const detuneGain = ctx.createGain();
      const harmGain = ctx.createGain();

      oscMain.type = 'sine';
      oscMain.frequency.setValueAtTime(freq, now);
      oscDetune.type = 'sine';
      oscDetune.frequency.setValueAtTime(freq * 1.0011, now); // +1.9 cents upright felt warmth
      oscHarm.type = 'triangle';
      oscHarm.frequency.setValueAtTime(freq * 2.0, now);

      // Velvet felt-damper lowpass sweep
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(isMelody ? 1280 : 680, now);
      filter.frequency.exponentialRampToValueAtTime(isMelody ? 340 : 210, now + dur * 0.85);

      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(peak, now + (isMelody ? 0.024 : 0.038));
      gain.gain.exponentialRampToValueAtTime(peak * 0.36, now + dur * 0.42);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + dur);

      detuneGain.gain.value = 0.42;
      harmGain.gain.value = isMelody ? 0.14 : 0.09;

      oscMain.connect(filter);
      oscDetune.connect(detuneGain);
      detuneGain.connect(filter);
      oscHarm.connect(harmGain);
      harmGain.connect(filter);
      filter.connect(gain);
      gain.connect(ctx.destination);

      oscMain.start(now);
      oscDetune.start(now);
      oscHarm.start(now);
      oscMain.stop(now + dur + 0.06);
      oscDetune.stop(now + dur + 0.06);
      oscHarm.stop(now + dur + 0.06);

      // Whisper-soft felt hammer key contact on melody notes
      if (isMelody) {
        const tapSrc = ctx.createBufferSource();
        tapSrc.buffer = this.getNoiseBuffer(ctx);
        const tapLp = ctx.createBiquadFilter();
        tapLp.type = 'lowpass';
        tapLp.frequency.setValueAtTime(520, now);
        const tapGain = ctx.createGain();
        tapGain.gain.setValueAtTime(0.0001, now);
        tapGain.gain.linearRampToValueAtTime(peak * 0.16, now + 0.004);
        tapGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.022);
        tapSrc.connect(tapLp);
        tapLp.connect(tapGain);
        tapGain.connect(ctx.destination);
        tapSrc.start(now, Math.random() * 0.15, 0.028);
      }
    };

    const tick = () => {
      if (this.muted || !this.ambientMusicEnabled) {
        this.stopAmbientPiano();
        return;
      }
      const beat = waltzBeats[this.pianoStep % waltzBeats.length];
      this.pianoStep++;
      if (beat.amp <= 0) return;

      beat.lh.forEach((f, idx) => {
        playFeltPianoVoice(f, beat.amp * (beat.lh.length > 1 ? 0.72 : 0.92), false, idx * 0.018);
      });
      if (beat.rh) {
        playFeltPianoVoice(beat.rh, beat.amp * 1.15, true, 0.006);
      }
    };

    tick();
    this.pianoTimer = window.setInterval(tick, 690);
  }

  public stopAmbientPiano(): void {
    if (this.pianoTimer !== null) {
      clearInterval(this.pianoTimer);
      this.pianoTimer = null;
    }
  }

  /**
   * Gentle pentatonic kalimba / music-box note for the 5-bar Meadow Chimes stand.
   * Bar indices 0..4 map to C5, D5, E5, G5, A5 (with subtle harmonic shimmer).
   */
  public playMeadowChimeNote(barIndex: number): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const pentatonic = [523.25, 587.33, 659.25, 783.99, 880.0];
    const idx = ((Math.round(barIndex) % pentatonic.length) + pentatonic.length) % pentatonic.length;
    const freq = pentatonic[idx];
    const now = ctx.currentTime;

    const osc = ctx.createOscillator();
    const overtone = ctx.createOscillator();
    const gain = ctx.createGain();
    const ovGain = ctx.createGain();

    osc.type = 'sine';
    osc.frequency.setValueAtTime(freq, now);
    overtone.type = 'triangle';
    overtone.frequency.setValueAtTime(freq * 2.0, now);

    const scale = this.gainScale() * Math.max(0.25, miConfigRef.current.bodyAudio.carouselMusicVolume);
    if (scale <= 0.001) return;

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.068 * scale, now + 0.007);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 1.05);

    ovGain.gain.setValueAtTime(0.0001, now);
    ovGain.gain.linearRampToValueAtTime(0.016 * scale, now + 0.005);
    ovGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.24);

    osc.connect(gain);
    overtone.connect(ovGain);
    gain.connect(ctx.destination);
    ovGain.connect(ctx.destination);

    osc.start(now);
    overtone.start(now);
    osc.stop(now + 1.1);
    overtone.stop(now + 0.28);
  }

  /** Soft hollow sketchbook rubber-ball bounce / kick thump */
  public playBallKick(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const scale = this.gainScale();
    if (scale <= 0.001) return;

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(165, now);
    osc.frequency.exponentialRampToValueAtTime(68, now + 0.11);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.095 * scale, now + 0.006);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.13);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.14);
  }

  /** Soft wooden toy-block tap / clatter when Mi stacks or topples blocks */
  public playBlockTopple(count = 2): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const scale = this.gainScale();
    if (scale <= 0.001) return;

    const taps = Math.max(1, Math.min(4, count));
    for (let i = 0; i < taps; i++) {
      const t = ctx.currentTime + i * 0.055 + Math.random() * 0.015;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'triangle';
      const base = 310 + i * 52 + Math.random() * 35;
      osc.frequency.setValueAtTime(base, t);
      osc.frequency.exponentialRampToValueAtTime(base * 0.52, t + 0.048);

      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.linearRampToValueAtTime(0.045 * scale, t + 0.004);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.06);

      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.07);
    }
  }
}

export const soundEngine = new SoundEngine();
