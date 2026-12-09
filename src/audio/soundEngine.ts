import type { CompanionMood, VoicePitchOption } from '../types';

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
  private lastKeyClickAt = 0;
  private noiseBuffer: AudioBuffer | null = null;

  public setMuted(muted: boolean): void {
    this.muted = muted;
    if (muted) {
      this.stopMusicBox();
      this.stopCarouselWaltz();
      this.stopAmbientPiano();
    } else if (this.ambientMusicEnabled && this.ctx?.state === 'running') {
      this.startAmbientPiano();
    }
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
  }

  public setVoicePitch(pitch: VoicePitchOption): void {
    this.voicePitch = pitch;
  }

  private pitchMultiplier(): number {
    if (this.voicePitch === 'low') return 0.86;
    if (this.voicePitch === 'bright') return 1.16;
    return 1.0;
  }

  public isMuted(): boolean {
    return this.muted;
  }

  private gainScale(): number {
    return this.masterVolume;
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
    if (this.muted) return null;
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

  /** Playful, rapid Animalese pitched vowel syllable synced to each revealed speech character */
  public playVoiceBlip(mood: CompanionMood, charCode: number): void {
    const ctx = this.getContext();
    if (!ctx) return;

    const now = ctx.currentTime;
    const moodBase: Record<CompanionMood, number> = {
      neutral: 392,
      curious: 440,
      happy: 493.88,
      smug: 370,
      annoyed: 330,
      confused: 415,
      sad: 311,
      surprised: 523.25,
      sleepy: 293.66,
      focused: 369.99,
    };

    const base = (moodBase[mood] ?? 392) * this.pitchMultiplier();
    // Soft pentatonic intervals stepping playfully per syllable
    const pentatonicOffsets = [0, 2, 4, 7, 9, 12];
    const semi = pentatonicOffsets[charCode % pentatonicOffsets.length];
    const freq = base * Math.pow(2, semi / 12) * (0.98 + Math.random() * 0.04);

    // Distinct soft vowel formant centers (a, e, i, o, u) mapped from charCode
    const vowelFormants = [980, 1480, 1850, 820, 690];
    const formantFreq = vowelFormants[charCode % vowelFormants.length];

    const osc = ctx.createOscillator();
    const harmonic = ctx.createOscillator();
    const bandpass = ctx.createBiquadFilter();
    const warmLowpass = ctx.createBiquadFilter();
    const gain = ctx.createGain();
    const harmGain = ctx.createGain();

    osc.type = 'triangle';
    const rise =
      mood === 'curious' || mood === 'confused' || mood === 'happy' || mood === 'surprised'
        ? 1.09
        : 0.94;
    osc.frequency.setValueAtTime(freq * 0.95, now);
    osc.frequency.exponentialRampToValueAtTime(freq * rise, now + 0.048);

    harmonic.type = 'sine';
    harmonic.frequency.setValueAtTime(freq * 2.0, now);
    harmonic.frequency.exponentialRampToValueAtTime(freq * 2.0 * rise, now + 0.048);
    harmGain.gain.value = 0.24;

    bandpass.type = 'bandpass';
    bandpass.frequency.setValueAtTime(formantFreq, now);
    bandpass.Q.setValueAtTime(2.2, now);

    warmLowpass.type = 'lowpass';
    warmLowpass.frequency.setValueAtTime(2200, now);
    warmLowpass.Q.setValueAtTime(0.8, now);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.068 * this.gainScale(), now + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.064);

    osc.connect(bandpass);
    harmonic.connect(harmGain);
    harmGain.connect(bandpass);
    bandpass.connect(warmLowpass);
    warmLowpass.connect(gain);
    gain.connect(ctx.destination);

    osc.start(now);
    harmonic.start(now);
    osc.stop(now + 0.072);
    harmonic.stop(now + 0.072);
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

  /** Soft padded chibi hop footstep */
  public playFootstep(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(165 + Math.random() * 28, now);
    osc.frequency.exponentialRampToValueAtTime(72, now + 0.06);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.05 * this.gainScale(), now + 0.006);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.065);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.07);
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

      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.052 * this.gainScale(), now + 0.008);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 1.15);

      bellGain.gain.setValueAtTime(0.0001, now);
      bellGain.gain.linearRampToValueAtTime(0.011 * this.gainScale(), now + 0.005);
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
   * Project Carousel Ep 6 — Nostalgic 3/4 wind-up carousel music-box waltz lullaby.
   * Gentle bell-like sine + triangle arpeggio whose tempo & pitch gradually slow as the spring winds down!
   */
  public startCarouselWaltz(
    durationMs = 35000,
    onProgress?: (energy: number) => void,
    onComplete?: () => void,
  ): void {
    this.stopCarouselWaltz();
    this.stopMusicBox();

    // Nostalgic 3/4 music-box waltz arpeggio (C major / Am / Fmaj7 / G7)
    const waltzMelody = [
      // Bar 1 (C)
      523.25, 659.25, 783.99, 1046.5, 783.99, 659.25,
      // Bar 2 (Am)
      440.0, 523.25, 659.25, 880.0, 659.25, 523.25,
      // Bar 3 (Fmaj7)
      349.23, 523.25, 659.25, 880.0, 659.25, 523.25,
      // Bar 4 (G7 -> E)
      392.0, 493.88, 587.33, 783.99, 659.25, 587.33,
      // Bar 5 (C high)
      523.25, 783.99, 1046.5, 987.77, 880.0, 783.99,
      // Bar 6 (Dm7 -> G -> C)
      587.33, 698.46, 880.0, 783.99, 659.25, 523.25,
    ];

    this.carouselWaltzActive = true;
    const startAt = Date.now();
    let stepIdx = 0;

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

      // Gentle mechanical spring slowdown in the final 30% of the waltz
      const windDown = progress > 0.7 ? (progress - 0.7) / 0.3 : 0; // 0 -> 1
      const pitchBend = 1.0 - windDown * windDown * 0.11; // subtle wistful flattening
      const noteIntervalMs = Math.round(330 + windDown * windDown * 340);

      const ctx = this.getContext();
      if (ctx) {
        const baseFreq = waltzMelody[stepIdx % waltzMelody.length] * pitchBend;
        const isDownbeat = stepIdx % 6 === 0;
        const now = ctx.currentTime;

        const sineOsc = ctx.createOscillator();
        const triOsc = ctx.createOscillator();
        const chimeOsc = ctx.createOscillator();
        const masterGain = ctx.createGain();
        const triGain = ctx.createGain();
        const chimeGain = ctx.createGain();

        sineOsc.type = 'sine';
        sineOsc.frequency.setValueAtTime(baseFreq, now);

        triOsc.type = 'triangle';
        triOsc.frequency.setValueAtTime(baseFreq * 2.0, now);

        chimeOsc.type = 'sine';
        chimeOsc.frequency.setValueAtTime(baseFreq * 3.004, now);

        const volBoost = isDownbeat ? 1.18 : 0.88;
        const fadeTail = 1.0 - windDown * 0.25;
        masterGain.gain.setValueAtTime(0.0001, now);
        masterGain.gain.linearRampToValueAtTime(
          0.048 * volBoost * fadeTail * this.gainScale(),
          now + 0.008,
        );
        masterGain.gain.exponentialRampToValueAtTime(0.0001, now + 1.05);

        triGain.gain.setValueAtTime(0.22, now);
        chimeGain.gain.setValueAtTime(0.0001, now);
        chimeGain.gain.linearRampToValueAtTime(
          0.012 * fadeTail * this.gainScale(),
          now + 0.005,
        );
        chimeGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.22);

        sineOsc.connect(masterGain);
        triOsc.connect(triGain);
        triGain.connect(masterGain);
        chimeOsc.connect(chimeGain);

        masterGain.connect(ctx.destination);
        chimeGain.connect(ctx.destination);

        sineOsc.start(now);
        triOsc.start(now);
        chimeOsc.start(now);
        sineOsc.stop(now + 1.1);
        triOsc.stop(now + 0.65);
        chimeOsc.stop(now + 0.24);
      }

      stepIdx++;
      this.carouselWaltzTimer = window.setTimeout(scheduleNext, noteIntervalMs);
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

  /** Crisp, subtle mechanical/woodblock creator key-click while typing in the input bar */
  public playKeyClick(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const nowMs = performance.now();
    if (nowMs - this.lastKeyClickAt < 28) return;
    this.lastKeyClickAt = nowMs;

    const now = ctx.currentTime;

    // 1. Soft woodblock body tap
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    const base = 840 + Math.random() * 180;
    osc.frequency.setValueAtTime(base, now);
    osc.frequency.exponentialRampToValueAtTime(base * 0.48, now + 0.018);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.026 * this.gainScale(), now + 0.002);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.024);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.028);

    // 2. Micro tactile mechanical click transient
    const noise = ctx.createBufferSource();
    noise.buffer = this.getNoiseBuffer(ctx);
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(2600 + Math.random() * 600, now);
    bp.Q.setValueAtTime(2.4, now);
    const nGain = ctx.createGain();
    nGain.gain.setValueAtTime(0.0001, now);
    nGain.gain.linearRampToValueAtTime(0.016 * this.gainScale(), now + 0.0015);
    nGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.014);
    noise.connect(bp);
    bp.connect(nGain);
    nGain.connect(ctx.destination);
    noise.start(now, Math.random() * 0.2, 0.018);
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
   * Sparse, melancholic yet gently bittersweet solo felt-piano soundtrack (A minor / Fmaj7 / Dm9 / Cmaj7).
   */
  public startAmbientPiano(): void {
    if (this.pianoTimer !== null || this.muted || !this.ambientMusicEnabled) return;

    const sequence: Array<{ notes: number[]; amp: number }> = [
      { notes: [110.0, 261.63, 329.63], amp: 0.024 }, // Am
      { notes: [493.88], amp: 0.016 },                // B4 (wistful add9)
      { notes: [523.25], amp: 0.018 },                // C5
      { notes: [329.63], amp: 0.015 },                // E4
      { notes: [174.61, 261.63, 329.63], amp: 0.023 }, // Fmaj7 (bittersweet warmth)
      { notes: [440.0], amp: 0.017 },                 // A4
      { notes: [392.0], amp: 0.016 },                 // G4
      { notes: [329.63], amp: 0.014 },                // E4
      { notes: [146.83, 261.63, 349.23], amp: 0.022 }, // Dm7
      { notes: [440.0], amp: 0.016 },                 // A4
      { notes: [329.63, 493.88], amp: 0.018 },        // E4+B4
      { notes: [523.25], amp: 0.015 },                // C5
      { notes: [164.81, 246.94, 329.63], amp: 0.021 }, // Em / E7sus
      { notes: [440.0], amp: 0.016 },                 // A4
      { notes: [261.63, 392.0], amp: 0.019 },         // Cmaj warm glimpse
      { notes: [329.63], amp: 0.014 },                // E4
    ];

    const playFeltNote = (freq: number, amp: number, delaySec: number) => {
      const ctx = this.getContext();
      if (!ctx || this.musicBoxTimer !== null || this.carouselWaltzActive) return;
      const now = ctx.currentTime + delaySec;

      const osc = ctx.createOscillator();
      const body = ctx.createOscillator();
      const filter = ctx.createBiquadFilter();
      const gain = ctx.createGain();
      const bodyGain = ctx.createGain();

      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, now);
      body.type = 'triangle';
      body.frequency.setValueAtTime(freq * 2.0, now);

      // Soft muted felt-piano lowpass decay
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(760, now);
      filter.frequency.exponentialRampToValueAtTime(260, now + 2.6);

      const peak = amp * this.gainScale();
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(peak, now + 0.055);
      gain.gain.exponentialRampToValueAtTime(peak * 0.34, now + 1.1);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 3.2);

      bodyGain.gain.value = 0.11;

      osc.connect(filter);
      body.connect(bodyGain);
      bodyGain.connect(filter);
      filter.connect(gain);
      gain.connect(ctx.destination);

      osc.start(now);
      body.start(now);
      osc.stop(now + 3.3);
      body.stop(now + 3.3);
    };

    const tick = () => {
      if (this.muted || !this.ambientMusicEnabled) {
        this.stopAmbientPiano();
        return;
      }
      const step = sequence[this.pianoStep % sequence.length];
      this.pianoStep++;
      step.notes.forEach((f, idx) => {
        playFeltNote(f, step.amp, idx * 0.065);
      });
    };

    tick();
    this.pianoTimer = window.setInterval(tick, 1820);
  }

  public stopAmbientPiano(): void {
    if (this.pianoTimer !== null) {
      clearInterval(this.pianoTimer);
      this.pianoTimer = null;
    }
  }
}

export const soundEngine = new SoundEngine();
