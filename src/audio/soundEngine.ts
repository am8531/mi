import type { CompanionMood, VoicePitchOption } from '../types';
import { miVoiceBlips } from './miVoiceBlips';
import { miConfigRef } from '../config/miTuneConfig';
import {
  computeBgmDuckTarget,
  computeEraAudioProfile,
  computeFoleyVariation,
  isQuietBgmEmotion,
} from './audioPolishMath';
import {
  deleteCustomMusicTrack,
  loadCustomMusicTrack,
  saveCustomMusicTrack,
  validateAudioArrayBuffer,
  type CustomMusicSlot,
  type CustomMusicStateSnapshot,
  type CustomTrackInfo,
} from './customMusicStorage';

export type { CustomMusicSlot, CustomMusicStateSnapshot, CustomTrackInfo };

const BUNDLED_AUDIO_CANDIDATES: Record<CustomMusicSlot, readonly string[]> = {
  default_bgm: [
    '/audio/default-bgm.mp3',
    '/audio/default-bgm.wav',
    '/audio/default-bgm.ogg',
    '/audio/default-bgm.m4a',
  ],
  carousel_bgm: [
    '/audio/carousel.mp3',
    '/audio/carousel.wav',
    '/audio/carousel.ogg',
    '/audio/carousel.m4a',
  ],
};

interface CustomTrackEntry {
  name: string | null;
  source: 'uploaded' | 'bundled' | 'synth';
  bytes: ArrayBuffer | null;
  buffer: AudioBuffer | null;
  sizeBytes?: number;
}

/** Global HMR cleanup hook so hot-reloading NEVER leaves an old music interval colliding with the new one! */
const GLOBAL_SOUND_CLEANUP_KEY = '__MI_SOUND_ENGINE_CLEANUP__';
const GLOBAL_CLEAN_BOOT_KEY = '__MI_SOUND_ENGINE_CLEAN_BOOT__';
type GlobalWithSoundCleanup = typeof globalThis & {
  [GLOBAL_SOUND_CLEANUP_KEY]?: () => void;
  [GLOBAL_CLEAN_BOOT_KEY]?: boolean;
};

/**
 * 100% Procedural Web Audio API Foley & Voice Synth Engine.
 * Zero external audio files. Unlocks cleanly on first user gesture.
 */
class SoundEngine {
  private ctx: AudioContext | null = null;
  private pianoBus: GainNode | null = null;
  private pianoBarBus: GainNode | null = null;
  private waltzBus: GainNode | null = null;
  // Shared downstream ducking & era crossfade bus (pianoBus & waltzBus remain isolated upstream!)
  private bgmDuckBus: GainNode | null = null;
  private bgmEraFilter: BiquadFilterNode | null = null;
  private winterHushSource: AudioBufferSourceNode | null = null;
  private winterHushGain: GainNode | null = null;
  private duckSpeaking = false;
  private duckMailOpen = false;
  private duckQuietEmotion = false;
  private activeEra: string = 'ep12_winter';
  private footstepIdx = 0;
  private paperPopIdx = 0;
  private penScratchIdx = 0;
  private crankClickIdx = 0;
  private latchIdx = 0;
  private muted = false;
  private masterVolume = 0.85;
  private voicePitch: VoicePitchOption = 'warm';
  private musicBoxTimer: number | null = null;
  private musicBoxNoteIndex = 0;
  private carouselWaltzTimer: number | null = null;
  private carouselWaltzActive = false;
  private ambientMusicEnabled = true;
  private pianoTimer: number | null = null;
  private pianoResumeTimer: number | null = null;
  private pianoStep = 0;
  private pianoSessionId = 0;
  private waltzSessionId = 0;
  private lastScratchAt = 0;
  private noiseBuffer: AudioBuffer | null = null;

  // Custom audio file playback (IndexedDB persisted uploads or optional public/audio/* drops)
  private customHydrationPromise: Promise<void> | null = null;
  private customSlotVersion: Record<CustomMusicSlot, number> = {
    default_bgm: 0,
    carousel_bgm: 0,
  };
  private customTracks: Record<CustomMusicSlot, CustomTrackEntry> = {
    default_bgm: { name: null, source: 'synth', bytes: null, buffer: null },
    carousel_bgm: { name: null, source: 'synth', bytes: null, buffer: null },
  };
  private customDefaultSource: AudioBufferSourceNode | null = null;
  private customCarouselSource: AudioBufferSourceNode | null = null;
  private customDefaultPlaying = false;
  private customMusicListeners = new Set<() => void>();
  private customMusicSnapshot: CustomMusicStateSnapshot = {
    default_bgm: { slot: 'default_bgm', name: 'Built-in synth', source: 'synth' },
    carousel_bgm: { slot: 'carousel_bgm', name: 'Built-in synth', source: 'synth' },
  };

  constructor() {
    if (typeof window !== 'undefined') {
      void this.ensureCustomMusicHydrated();
    }
  }

  public getCustomMusicState(): CustomMusicStateSnapshot {
    return this.customMusicSnapshot;
  }

  public subscribeCustomMusic(listener: () => void): () => void {
    this.customMusicListeners.add(listener);
    return () => {
      this.customMusicListeners.delete(listener);
    };
  }

  private notifyCustomMusicListeners(): void {
    const buildInfo = (slot: CustomMusicSlot): CustomTrackInfo => {
      const entry = this.customTracks[slot];
      return {
        slot,
        name: entry.name ?? 'Built-in synth',
        source: entry.source,
        sizeBytes: entry.sizeBytes,
      };
    };
    this.customMusicSnapshot = {
      default_bgm: buildInfo('default_bgm'),
      carousel_bgm: buildInfo('carousel_bgm'),
    };
    for (const listener of this.customMusicListeners) {
      try {
        listener();
      } catch {
        /* ignore subscriber errors */
      }
    }
  }

  private async probeBundledAudio(slot: CustomMusicSlot): Promise<{ name: string; bytes: ArrayBuffer } | null> {
    if (typeof fetch !== 'function' || typeof window === 'undefined') return null;
    for (const url of BUNDLED_AUDIO_CANDIDATES[slot]) {
      try {
        const res = await fetch(url, { cache: 'no-cache' });
        if (!res.ok) continue;
        const ct = (res.headers.get('content-type') || '').toLowerCase();
        // Reject Vite / SPA HTML fallbacks immediately without downloading HTML
        if (
          !ct ||
          ct.includes('text/html') ||
          (!ct.startsWith('audio/') && ct !== 'application/ogg' && ct !== 'video/mp4' && ct !== 'video/webm')
        ) {
          continue;
        }
        const bytes = await res.arrayBuffer();
        if (!validateAudioArrayBuffer(bytes, ct)) continue;
        const name = url.split('/').pop() || url;
        return { name, bytes };
      } catch {
        /* ignore network errors for optional static audio */
      }
    }
    return null;
  }

  public ensureCustomMusicHydrated(): Promise<void> {
    if (typeof window === 'undefined') return Promise.resolve();
    if (this.customHydrationPromise) return this.customHydrationPromise;

    this.customHydrationPromise = (async () => {
      const slots: CustomMusicSlot[] = ['default_bgm', 'carousel_bgm'];
      let changed = false;

      await Promise.all(
        slots.map(async (slot) => {
          const startVersion = this.customSlotVersion[slot];
          const stored = await loadCustomMusicTrack(slot);
          if (this.customSlotVersion[slot] !== startVersion) return;

          if (stored && validateAudioArrayBuffer(stored.bytes, stored.mimeType)) {
            this.customTracks[slot] = {
              name: stored.name,
              source: 'uploaded',
              bytes: stored.bytes,
              buffer: null,
              sizeBytes: stored.bytes.byteLength,
            };
            changed = true;
            return;
          }

          const bundled = await this.probeBundledAudio(slot);
          if (this.customSlotVersion[slot] !== startVersion) return;
          if (bundled) {
            this.customTracks[slot] = {
              name: bundled.name,
              source: 'bundled',
              bytes: bundled.bytes,
              buffer: null,
              sizeBytes: bundled.bytes.byteLength,
            };
            changed = true;
          }
        }),
      );

      if (changed) {
        this.notifyCustomMusicListeners();
        // If fallback procedural piano already started before IndexedDB resolved, swap seamlessly!
        if (
          this.customTracks.default_bgm.bytes &&
          this.pianoTimer !== null &&
          !this.customDefaultPlaying &&
          !this.muted &&
          this.ambientMusicEnabled &&
          !this.carouselWaltzActive &&
          this.musicBoxTimer === null &&
          this.ctx?.state === 'running'
        ) {
          this.stopAmbientPiano();
          this.startAmbientPiano();
        }
      }
    })();

    return this.customHydrationPromise;
  }

  private async decodeCustomSlot(slot: CustomMusicSlot, ctx: AudioContext): Promise<AudioBuffer | null> {
    const entry = this.customTracks[slot];
    if (!entry.bytes) return null;
    if (entry.buffer && entry.buffer.sampleRate === ctx.sampleRate) {
      return entry.buffer;
    }
    const version = this.customSlotVersion[slot];
    try {
      // Slice a fresh copy because decodeAudioData detaches the passed ArrayBuffer
      const decoded = await ctx.decodeAudioData(entry.bytes.slice(0));
      if (this.customSlotVersion[slot] === version) {
        this.customTracks[slot].buffer = decoded;
      }
      return decoded;
    } catch {
      return null;
    }
  }

  public async setCustomMusicFile(
    slot: CustomMusicSlot,
    file: File,
  ): Promise<{ ok: boolean; error?: string; name?: string }> {
    try {
      const bytes = await file.arrayBuffer();
      if (!validateAudioArrayBuffer(bytes, file.type)) {
        return { ok: false, error: 'Unsupported or empty audio file.' };
      }

      this.unlock();
      let decoded: AudioBuffer | null = null;
      if (this.ctx) {
        try {
          decoded = await this.ctx.decodeAudioData(bytes.slice(0));
        } catch {
          return {
            ok: false,
            error: 'Browser could not decode this audio file. Try .mp3, .wav, .ogg, or .m4a.',
          };
        }
      }

      await saveCustomMusicTrack(slot, file.name, file.type || 'audio/mpeg', bytes);
      this.customSlotVersion[slot]++;
      this.customTracks[slot] = {
        name: file.name,
        source: 'uploaded',
        bytes,
        buffer: decoded,
        sizeBytes: bytes.byteLength,
      };
      this.notifyCustomMusicListeners();

      if (slot === 'default_bgm') {
        this.stopAmbientPiano();
        if (!this.muted && this.ambientMusicEnabled && !this.carouselWaltzActive && this.musicBoxTimer === null) {
          if (this.ctx && this.ctx.state === 'suspended') {
            this.ctx
              .resume()
              .then(() => {
                if (!this.muted && this.ambientMusicEnabled && !this.carouselWaltzActive && this.musicBoxTimer === null) {
                  this.startAmbientPiano();
                }
              })
              .catch(() => {
                /* ignore */
              });
          } else if (this.ctx?.state === 'running') {
            this.startAmbientPiano();
          }
        }
      } else if (slot === 'carousel_bgm' && this.carouselWaltzActive) {
        this.stopCarouselWaltz(false);
      }

      return { ok: true, name: file.name };
    } catch {
      return { ok: false, error: 'Failed to read audio file.' };
    }
  }

  public async clearCustomMusic(slot: CustomMusicSlot): Promise<void> {
    this.customSlotVersion[slot]++;
    const clearVersion = this.customSlotVersion[slot];
    await deleteCustomMusicTrack(slot);
    if (this.customSlotVersion[slot] !== clearVersion) return;

    this.customTracks[slot] = { name: null, source: 'synth', bytes: null, buffer: null };
    const bundled = await this.probeBundledAudio(slot);
    if (this.customSlotVersion[slot] !== clearVersion) return;
    if (bundled) {
      this.customTracks[slot] = {
        name: bundled.name,
        source: 'bundled',
        bytes: bundled.bytes,
        buffer: null,
        sizeBytes: bundled.bytes.byteLength,
      };
    }
    this.notifyCustomMusicListeners();

    if (slot === 'default_bgm') {
      this.stopAmbientPiano();
      if (
        !this.muted &&
        this.ambientMusicEnabled &&
        !this.carouselWaltzActive &&
        this.musicBoxTimer === null &&
        this.ctx?.state === 'running'
      ) {
        this.startAmbientPiano();
      }
    } else if (slot === 'carousel_bgm' && this.carouselWaltzActive) {
      this.stopCarouselWaltz(true);
    }
  }

  private computeCustomDefaultGain(): number {
    return Math.max(
      0.0001,
      this.gainScale() * Math.max(0.15, miConfigRef.current.bodyAudio.ambientDroneVolume) * 0.52,
    );
  }

  private computeCustomCarouselGain(fadeTail = 1.0): number {
    return Math.max(
      0.0001,
      this.gainScale() *
        Math.max(0.15, miConfigRef.current.bodyAudio.carouselMusicVolume) *
        0.65 *
        fadeTail,
    );
  }

  private syncActiveCustomGains(): void {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    if (this.customDefaultPlaying && this.customDefaultSource && this.pianoBus) {
      try {
        this.pianoBus.gain.setTargetAtTime(this.computeCustomDefaultGain(), now, 0.06);
      } catch {
        /* ignore */
      }
    }
    if (this.carouselWaltzActive && this.customCarouselSource && this.waltzBus) {
      try {
        this.waltzBus.gain.setTargetAtTime(this.computeCustomCarouselGain(1.0), now, 0.06);
      } catch {
        /* ignore */
      }
    }
  }

  /** Immediately stop every music timer, silence active gain buses, and close AudioContext. */
  public disposeAllMusic(): void {
    this.stopMusicBox();
    this.stopCarouselWaltz(false);
    this.stopAmbientPiano();
    if (this.pianoResumeTimer !== null) {
      clearTimeout(this.pianoResumeTimer);
      this.pianoResumeTimer = null;
    }
    this.pianoBus = null;
    this.pianoBarBus = null;
    this.waltzBus = null;
    this.bgmDuckBus = null;
    this.bgmEraFilter = null;
    try {
      this.winterHushSource?.stop();
    } catch {
      /* already stopped */
    }
    this.winterHushSource = null;
    this.winterHushGain = null;
    this.customTracks.default_bgm.buffer = null;
    this.customTracks.carousel_bgm.buffer = null;
    if (this.ctx) {
      try {
        void this.ctx.close();
      } catch {
        /* ignore close errors */
      }
      this.ctx = null;
    }
  }

  public setMuted(muted: boolean): void {
    this.muted = muted;
    miVoiceBlips.setMuted(muted);
    if (muted) {
      this.stopMusicBox();
      this.stopCarouselWaltz(false);
      this.stopAmbientPiano();
    } else if (this.ambientMusicEnabled && !this.carouselWaltzActive && this.ctx?.state === 'running') {
      this.startAmbientPiano();
    }
    this.syncWinterAirHush(0.3);
  }

  public setVoiceBlipsEnabled(enabled: boolean): void {
    miVoiceBlips.setEnabled(enabled);
  }

  public setAmbientMusicEnabled(enabled: boolean): void {
    this.ambientMusicEnabled = enabled;
    if (!enabled) {
      this.stopAmbientPiano();
    } else if (!this.muted && !this.carouselWaltzActive && this.ctx?.state === 'running') {
      this.startAmbientPiano();
    }
  }

  public setMasterVolume(vol: number): void {
    this.masterVolume = Math.max(0, Math.min(1, vol));
    miVoiceBlips.setMasterVolume(this.masterVolume);
    this.syncActiveCustomGains();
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
    void this.ensureCustomMusicHydrated();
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
          if (this.ambientMusicEnabled && !this.muted && !this.carouselWaltzActive && this.musicBoxTimer === null) {
            this.startAmbientPiano();
          }
          this.syncWinterAirHush(0.9);
        })
        .catch(() => {
          /* ignore autoplay rejection until next gesture */
        });
    } else if (
      this.ctx.state === 'running' &&
      this.ambientMusicEnabled &&
      !this.muted &&
      !this.carouselWaltzActive &&
      this.musicBoxTimer === null
    ) {
      this.startAmbientPiano();
      this.syncWinterAirHush(0.9);
    } else if (this.ctx.state === 'running') {
      this.syncWinterAirHush(0.9);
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

  /** Ensures the shared downstream ducking + era low-pass bus exists for both BGM buses. */
  private ensureBgmOutputBus(ctx: AudioContext): GainNode {
    if (!this.bgmDuckBus || this.bgmDuckBus.context !== ctx || !this.bgmEraFilter || this.bgmEraFilter.context !== ctx) {
      const duck = ctx.createGain();
      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.Q.setValueAtTime(0.45, ctx.currentTime);
      const target = computeBgmDuckTarget({
        isSpeaking: this.duckSpeaking,
        mailOpen: this.duckMailOpen,
        quietEmotion: this.duckQuietEmotion,
        era: this.activeEra,
      });
      duck.gain.setValueAtTime(target.gainScale, ctx.currentTime);
      filter.frequency.setValueAtTime(target.lowpassHz, ctx.currentTime);
      duck.connect(filter);
      filter.connect(ctx.destination);
      this.bgmDuckBus = duck;
      this.bgmEraFilter = filter;
    }
    return this.bgmDuckBus;
  }

  private applyBgmDuckSmoothly(overrideTimeConstSec?: number): void {
    if (!this.ctx || !this.bgmDuckBus || !this.bgmEraFilter) return;
    if (this.bgmDuckBus.context !== this.ctx) return;
    const target = computeBgmDuckTarget({
      isSpeaking: this.duckSpeaking,
      mailOpen: this.duckMailOpen,
      quietEmotion: this.duckQuietEmotion,
      era: this.activeEra,
    });
    const tc = overrideTimeConstSec ?? target.timeConstantSec;
    const now = this.ctx.currentTime;
    try {
      this.bgmDuckBus.gain.setTargetAtTime(target.gainScale, now, tc);
      this.bgmEraFilter.frequency.setTargetAtTime(target.lowpassHz, now, tc);
    } catch {
      /* ignore */
    }
  }

  public setSpeakingDuck(speaking: boolean): void {
    if (this.duckSpeaking === speaking) return;
    this.duckSpeaking = speaking;
    this.applyBgmDuckSmoothly();
  }

  public setMailDuck(open: boolean): void {
    if (this.duckMailOpen === open) return;
    this.duckMailOpen = open;
    this.applyBgmDuckSmoothly();
  }

  public setEmotionDuck(emotion: string | null | undefined): void {
    const quiet = isQuietBgmEmotion(emotion);
    if (this.duckQuietEmotion === quiet) return;
    this.duckQuietEmotion = quiet;
    this.applyBgmDuckSmoothly();
  }

  public setEraAudioProfile(era: string): void {
    if (this.activeEra === era) return;
    this.activeEra = era;
    // Smooth 0.75s atmospheric crossfade across eras
    this.applyBgmDuckSmoothly(0.75);
    this.syncWinterAirHush(0.8);
  }

  /** Whisper-soft filtered winter breeze room-tone in ep12_winter & twilight (ducks & mutes cleanly). */
  private syncWinterAirHush(rampSec = 0.6): void {
    const ctx = this.ctx;
    if (!ctx || ctx.state !== 'running') return;
    const wantWinterHush =
      !this.muted && (this.activeEra === 'ep12_winter' || this.activeEra === 'twilight');
    const scale = this.gainScale();

    if (wantWinterHush && scale > 0.001 && !this.winterHushSource) {
      try {
        const len = Math.floor(ctx.sampleRate * 2.0);
        const buf = ctx.createBuffer(1, len, ctx.sampleRate);
        const ch = buf.getChannelData(0);
        let b0 = 0;
        let b1 = 0;
        for (let i = 0; i < len; i++) {
          const w = Math.random() * 2 - 1;
          b0 = 0.965 * b0 + w * 0.035;
          b1 = 0.92 * b1 + b0 * 0.08;
          ch[i] = b1 * 0.85;
        }
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.loop = true;
        const lp = ctx.createBiquadFilter();
        lp.type = 'lowpass';
        lp.frequency.setValueAtTime(340, ctx.currentTime);
        const gain = ctx.createGain();
        gain.gain.setValueAtTime(0.0001, ctx.currentTime);
        src.connect(lp);
        lp.connect(gain);
        gain.connect(ctx.destination);
        src.start(ctx.currentTime);
        this.winterHushSource = src;
        this.winterHushGain = gain;
      } catch {
        /* ignore WebAudio init errors */
      }
    }

    if (this.winterHushGain) {
      const targetGain = wantWinterHush
        ? (this.activeEra === 'twilight' ? 0.011 : 0.0075) * scale
        : 0.0001;
      const now = ctx.currentTime;
      const tc = Math.max(0.05, rampSec / 3);
      try {
        this.winterHushGain.gain.setTargetAtTime(Math.max(0.0001, targetGain), now, tc);
      } catch {
        this.winterHushGain.gain.value = targetGain;
      }
    }
  }

  /** Gentle felt-tip pen scratching noise while user or AI draws (varied per stroke) */
  public playPenScratch(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const nowMs = performance.now();
    if (nowMs - this.lastScratchAt < 48) return;
    this.lastScratchAt = nowMs;

    const v = computeFoleyVariation('pen', this.penScratchIdx++, Math.random());
    const now = ctx.currentTime;
    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);

    const bandpass = ctx.createBiquadFilter();
    bandpass.type = 'bandpass';
    bandpass.frequency.setValueAtTime(2250 * v.filterMul, now);
    bandpass.Q.setValueAtTime(2.0 + Math.random() * 1.4, now);

    const dur = 0.06 * v.durationMul;
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.032 * v.gainMul * this.gainScale(), now + 0.01);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur);

    src.connect(bandpass);
    bandpass.connect(gain);
    gain.connect(ctx.destination);

    src.start(now, Math.random() * 0.25, dur + 0.008);
  }

  /** Grounded felt/snow footstep tap scaled by carried weight, era surface & alternating foot variation */
  public playFootstep(weight = 0): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const w = Math.max(0, Math.min(1, weight));
    const v = computeFoleyVariation('footstep', this.footstepIdx++, Math.random());
    const eraProf = computeEraAudioProfile(this.activeEra);
    const scale = this.gainScale() * miConfigRef.current.bodyAudio.footstepVolume * (1 + w * 0.55) * v.gainMul;
    if (scale <= 0.001) return;

    // Grounded body-mass low thump (alternating left/right foot pitch + carried mass)
    const osc = ctx.createOscillator();
    const oscGain = ctx.createGain();
    osc.type = 'sine';
    const startHz = (114 - w * 24) * v.pitchMul;
    const dur = (0.044 + w * 0.015) * v.durationMul;
    osc.frequency.setValueAtTime(startHz, now);
    osc.frequency.exponentialRampToValueAtTime(Math.max(36, 52 * v.pitchMul - w * 10), now + dur);

    oscGain.gain.setValueAtTime(0.0001, now);
    oscGain.gain.linearRampToValueAtTime((0.026 + w * 0.018) * scale, now + 0.005);
    oscGain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.006);

    osc.connect(oscGain);
    oscGain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + dur + 0.018);

    // Whisper-soft era-colored snow/paper crunch
    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);
    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(Math.max(260, (eraProf.footstepFilterHz - w * 110) * v.filterMul), now);
    const noiseGain = ctx.createGain();
    noiseGain.gain.setValueAtTime(0.0001, now);
    noiseGain.gain.linearRampToValueAtTime((0.014 + w * 0.008) * scale * eraProf.footstepNoiseGainMul, now + 0.004);
    noiseGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.04 * v.durationMul);

    src.connect(lp);
    lp.connect(noiseGain);
    noiseGain.connect(ctx.destination);
    src.start(now, Math.random() * 0.25, 0.048 * v.durationMul + 0.008);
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

  /** Delicate crisp glass chime-tap when Mi or the user taps the Ep 11 standing mirror */
  public playMirrorTap(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const scale = this.gainScale();
    if (scale <= 0.001) return;

    const jitter = 0.96 + Math.random() * 0.08;
    const freqs = [1940 * jitter, 3120 * jitter];
    for (let i = 0; i < freqs.length; i++) {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = i === 0 ? 'sine' : 'triangle';
      osc.frequency.setValueAtTime(freqs[i], now);
      osc.frequency.exponentialRampToValueAtTime(freqs[i] * 0.985, now + 0.09);
      const peak = (i === 0 ? 0.042 : 0.018) * scale;
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(peak, now + 0.004);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + (i === 0 ? 0.11 : 0.065));
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.13);
    }
  }

  /** Soft warm amber ember hum/click when Mi warms by or toggles the Ep 12 lantern */
  public playLanternWarmth(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const scale = this.gainScale();
    if (scale <= 0.001) return;

    // Gentle latch click + warm low ember swell
    const osc = ctx.createOscillator();
    const lp = ctx.createBiquadFilter();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(248, now);
    osc.frequency.exponentialRampToValueAtTime(164, now + 0.11);
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(620, now);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.048 * scale, now + 0.014);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.14);
    osc.connect(lp);
    lp.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.16);
  }

  /** Soft hollow ceramic/wood slide when the 3 shell cups shuffle across the snowy disc */
  public playCupSlide(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const scale = this.gainScale();
    if (scale <= 0.001) return;

    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(680 + Math.random() * 160, now);
    bp.Q.setValueAtTime(2.6, now);
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.0001, now);
    g.gain.linearRampToValueAtTime(0.065 * scale, now + 0.025);
    g.gain.exponentialRampToValueAtTime(0.0001, now + 0.16);
    src.connect(bp);
    bp.connect(g);
    g.connect(ctx.destination);
    src.start(now, Math.random() * 0.12, 0.18);
  }

  /** Crisp hollow ceramic/wood cup lift clack when revealing a shell cup */
  public playCupLift(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const scale = this.gainScale();
    if (scale <= 0.001) return;

    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'triangle';
    const base = 470 + Math.random() * 70;
    osc.frequency.setValueAtTime(base, now);
    osc.frequency.exponentialRampToValueAtTime(base * 1.62, now + 0.055);
    g.gain.setValueAtTime(0.0001, now);
    g.gain.linearRampToValueAtTime(0.058 * scale, now + 0.006);
    g.gain.exponentialRampToValueAtTime(0.0001, now + 0.085);
    osc.connect(g);
    g.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.095);
  }

  /** Crisp ink/graphite stroke scratch when placing an X or O on the ground Tic-Tac-Toe grid */
  public playChalkMark(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const scale = this.gainScale();
    if (scale <= 0.001) return;

    for (let stroke = 0; stroke < 2; stroke++) {
      const t0 = now + stroke * 0.048;
      const src = ctx.createBufferSource();
      src.buffer = this.getNoiseBuffer(ctx);
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(2200 + stroke * 480 + Math.random() * 250, t0);
      bp.Q.setValueAtTime(2.2, t0);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, t0);
      g.gain.linearRampToValueAtTime(0.068 * scale, t0 + 0.008);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.058);
      src.connect(bp);
      bp.connect(g);
      g.connect(ctx.destination);
      src.start(t0, Math.random() * 0.2, 0.068);
    }
  }

  /** Delicate shimmering watering-can sprinkle cascade over the crayon flower garden */
  public playWaterPour(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const scale = this.gainScale();
    if (scale <= 0.001) return;

    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);
    const hp = ctx.createBiquadFilter();
    hp.type = 'bandpass';
    hp.frequency.setValueAtTime(2950, now);
    hp.Q.setValueAtTime(1.1, now);
    const nGain = ctx.createGain();
    nGain.gain.setValueAtTime(0.0001, now);
    nGain.gain.linearRampToValueAtTime(0.045 * scale, now + 0.04);
    nGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.26);
    src.connect(hp);
    hp.connect(nGain);
    nGain.connect(ctx.destination);
    src.start(now, 0, 0.28);

    const dropFreqs = [920, 1180, 1460];
    for (let i = 0; i < dropFreqs.length; i++) {
      const t0 = now + 0.025 + i * 0.058;
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(dropFreqs[i], t0);
      osc.frequency.exponentialRampToValueAtTime(dropFreqs[i] * 1.28, t0 + 0.042);
      g.gain.setValueAtTime(0.0001, t0);
      g.gain.linearRampToValueAtTime(0.028 * scale, t0 + 0.006);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.055);
      osc.connect(g);
      g.connect(ctx.destination);
      osc.start(t0);
      osc.stop(t0 + 0.065);
    }
  }

  /** Crisp paper crinkle & pop with subtle pitch/velocity variation */
  public playPaperPop(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const v = computeFoleyVariation('paper', this.paperPopIdx++, Math.random());

    const src = ctx.createBufferSource();
    src.buffer = this.getNoiseBuffer(ctx);
    const hp = ctx.createBiquadFilter();
    hp.type = 'bandpass';
    hp.frequency.setValueAtTime(3200 * v.filterMul, now);
    hp.Q.setValueAtTime(1.0 + Math.random() * 0.45, now);

    const nDur = 0.11 * v.durationMul;
    const noiseGain = ctx.createGain();
    noiseGain.gain.setValueAtTime(0.0001, now);
    noiseGain.gain.linearRampToValueAtTime(0.085 * v.gainMul * this.gainScale(), now + 0.012);
    noiseGain.gain.exponentialRampToValueAtTime(0.0001, now + nDur);

    src.connect(hp);
    hp.connect(noiseGain);
    noiseGain.connect(ctx.destination);
    src.start(now, Math.random() * 0.18, nDur + 0.015);

    // Subtle tonal pop
    const osc = ctx.createOscillator();
    const popGain = ctx.createGain();
    osc.type = 'triangle';
    const startPop = 290 * v.pitchMul;
    osc.frequency.setValueAtTime(startPop, now);
    osc.frequency.exponentialRampToValueAtTime(startPop * 2.12, now + 0.055 * v.durationMul);
    popGain.gain.setValueAtTime(0.0001, now);
    popGain.gain.linearRampToValueAtTime(0.06 * v.gainMul * this.gainScale(), now + 0.008);
    popGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.08 * v.durationMul);

    osc.connect(popGain);
    popGain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.095 * v.durationMul);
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

  /** Soft tactile ratchet click while Mi winds the carousel music box crank */
  public playCrankClick(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const v = computeFoleyVariation('crank', this.crankClickIdx++, Math.random());
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    const base = 980 * v.pitchMul;
    const dur = 0.028 * v.durationMul;
    osc.frequency.setValueAtTime(base, now);
    osc.frequency.exponentialRampToValueAtTime(base * 0.45, now + dur);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.042 * v.gainMul * this.gainScale(), now + 0.003);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur + 0.005);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + dur + 0.01);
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
   * Project Carousel Ep 6 ("until it stops") & Short "My Little Music Machine" ("Playing a game with my ai") —
   * Authentic `Carousel 01` crystalline antique wind-up miniature music-box carousel waltz (A Minor / C Major /
   * Fmaj7 / E7). Plucked steel-comb music-box tines + delicate hollow wooden box resonance, strictly muting
   * the default piano while playing, with the iconic "until it stops" mechanical spring slowdown & pitch droop!
   */
  public startCarouselWaltz(
    durationMs = 35000,
    onProgress?: (energy: number) => void,
    onComplete?: () => void,
  ): void {
    this.stopCarouselWaltz(false);
    this.stopMusicBox();
    // Strictly silence ambient piano while the carousel plays — zero track collision!
    this.stopAmbientPiano();

    // 16-bar (48-beat) bittersweet, hauntingly sweet miniature music-box waltz in A Minor / C Major
    // Beat 1: delicate music-box bass tine + melody tine; Beats 2 & 3: soft inner music-box chime + melody
    const waltzBeats: ReadonlyArray<{ mel: number; grace?: number; comb: readonly number[] }> = [
      // Bar 1: Am (wistful opening chime)
      { mel: 659.25, comb: [220.0] },                 // E5 / A3
      { mel: 880.0, comb: [261.63, 329.63] },         // A5 / C4+E4
      { mel: 830.61, comb: [261.63, 329.63] },        // G#5
      // Bar 2: E7 / Am
      { mel: 659.25, comb: [164.81] },                // E5 / E3
      { mel: 987.77, comb: [246.94, 329.63] },        // B5 / B3+E4
      { mel: 880.0, comb: [246.94, 329.63] },         // A5
      // Bar 3: Am (soaring fragile peak)
      { mel: 1046.5, comb: [220.0] },                 // C6 / A3
      { mel: 987.77, comb: [261.63, 329.63] },        // B5
      { mel: 880.0, comb: [261.63, 329.63] },         // A5
      // Bar 4: Fmaj7 (sweet bittersweet sigh)
      { mel: 880.0, comb: [174.61] },                 // A5 / F3
      { mel: 783.99, comb: [261.63, 329.63] },        // G5 / C4+E4
      { mel: 698.46, comb: [220.0, 261.63] },         // F5 / A3+C4
      // Bar 5: C major (warm nostalgic carousel glow)
      { mel: 783.99, comb: [261.63] },                // G5 / C4
      { mel: 659.25, comb: [329.63, 392.0] },         // E5 / E4+G4
      { mel: 523.25, comb: [329.63, 392.0] },         // C5
      // Bar 6: G major
      { mel: 587.33, comb: [196.0] },                 // D5 / G3
      { mel: 783.99, comb: [246.94, 293.66] },        // G5 / B3+D4
      { mel: 698.46, comb: [246.94, 293.66] },        // F5
      // Bar 7: Dm7
      { mel: 659.25, comb: [146.83] },                // E5 / D3
      { mel: 587.33, comb: [220.0, 261.63] },         // D5 / A3+C4
      { mel: 523.25, comb: [220.0, 261.63] },         // C5
      // Bar 8: E7 (gentle music-box turnaround)
      { mel: 493.88, comb: [164.81] },                // B4 / E3
      { mel: 659.25, comb: [207.65, 246.94] },        // E5 / G#3+B3
      { mel: 830.61, comb: [207.65, 246.94] },        // G#5
      // Bar 9: Am (crystalline high chorus)
      { mel: 880.0, comb: [220.0] },                  // A5 / A3
      { mel: 1046.5, comb: [261.63, 329.63] },        // C6
      { mel: 987.77, comb: [261.63, 329.63] },        // B5
      // Bar 10: Fmaj7
      { mel: 880.0, comb: [174.61] },                 // A5 / F3
      { mel: 698.46, comb: [220.0, 329.63] },         // F5
      { mel: 659.25, comb: [220.0, 329.63] },         // E5
      // Bar 11: G -> G7
      { mel: 587.33, comb: [196.0] },                 // D5 / G3
      { mel: 783.99, comb: [246.94, 293.66] },        // G5
      { mel: 987.77, comb: [246.94, 349.23] },        // B5
      // Bar 12: Cmaj7 (delicate sparkle)
      { mel: 1046.5, comb: [261.63] },                // C6 / C4
      { mel: 0, comb: [329.63, 392.0] },              // (ring)
      { mel: 783.99, comb: [329.63, 392.0] },         // G5
      // Bar 13: Dm7
      { mel: 698.46, comb: [146.83] },                // F5 / D3
      { mel: 659.25, comb: [220.0, 261.63] },         // E5
      { mel: 587.33, comb: [220.0, 261.63] },         // D5
      // Bar 14: Am/C
      { mel: 659.25, comb: [261.63] },                // E5 / C4
      { mel: 523.25, comb: [220.0, 329.63] },         // C5
      { mel: 440.0, comb: [220.0, 329.63] },          // A4
      // Bar 15: E7 (wistful slowing tension)
      { mel: 493.88, comb: [164.81] },                // B4 / E3
      { mel: 587.33, comb: [207.65, 246.94] },        // D5
      { mel: 830.61, comb: [207.65, 246.94] },        // G#5
      // Bar 16: Am resolve
      { mel: 880.0, comb: [220.0] },                  // A5 / A3
      { mel: 0, comb: [261.63, 329.63] },             // (ring)
      { mel: 659.25, comb: [261.63, 329.63] },        // E5
    ];

    this.carouselWaltzActive = true;
    const mySession = ++this.waltzSessionId;
    const startAt = Date.now();

    // If user uploaded or bundled a real Carousel audio file, play it through waltzBus
    // with authentic Ep 6 ("until it stops") mechanical spring slowdown & pitch droop!
    if (this.customTracks.carousel_bgm.bytes) {
      const ctx = this.getContext();
      if (ctx) {
        void this.decodeCustomSlot('carousel_bgm', ctx).then((buffer) => {
          if (
            !buffer ||
            !this.carouselWaltzActive ||
            this.waltzSessionId !== mySession ||
            this.muted ||
            !this.ctx ||
            this.ctx !== ctx
          ) {
            return;
          }
          const now = ctx.currentTime;
          const bus = ctx.createGain();
          bus.gain.setValueAtTime(0.0001, now);
          bus.gain.linearRampToValueAtTime(this.computeCustomCarouselGain(1.0), now + 0.24);
          bus.connect(this.ensureBgmOutputBus(ctx));
          this.waltzBus = bus;

          const src = ctx.createBufferSource();
          src.buffer = buffer;
          src.loop = true;
          src.playbackRate.setValueAtTime(1.0, now);
          src.connect(bus);
          src.start(now);
          this.customCarouselSource = src;
        });
      }

      const tickCustomCarousel = () => {
        if (!this.carouselWaltzActive || this.waltzSessionId !== mySession) return;
        const elapsed = Date.now() - startAt;
        if (elapsed >= durationMs) {
          this.stopCarouselWaltz(false);
          onProgress?.(0);
          onComplete?.();
          this.scheduleAmbientPianoResume(1400);
          return;
        }

        const progress = elapsed / durationMs; // 0 -> 1
        const energy = Math.max(0, 1 - progress);
        onProgress?.(energy);

        // Authentic Ep 6 ("until it stops") mechanical spring wind-down in final 30%
        const windDown = progress > 0.7 ? (progress - 0.7) / 0.3 : 0; // 0 -> 1
        const targetRate = Math.max(0.68, 1.0 - windDown * windDown * 0.30);
        const fadeTail =
          progress > 0.86
            ? Math.max(0.02, 1.0 - ((progress - 0.86) / 0.14) * 0.94)
            : 1.0 - windDown * 0.22;

        if (this.ctx) {
          const now = this.ctx.currentTime;
          if (this.customCarouselSource) {
            try {
              this.customCarouselSource.playbackRate.setTargetAtTime(targetRate, now, 0.08);
            } catch {
              /* ignore */
            }
          }
          if (this.waltzBus) {
            try {
              this.waltzBus.gain.setTargetAtTime(this.computeCustomCarouselGain(fadeTail), now, 0.06);
            } catch {
              /* ignore */
            }
          }
        }

        this.carouselWaltzTimer = window.setTimeout(tickCustomCarousel, 60);
      };

      tickCustomCarousel();
      return;
    }

    let stepIdx = 0;

    const playMusicBoxTine = (
      ctx: AudioContext,
      freq: number,
      amp: number,
      dur: number,
      isMelody: boolean,
    ) => {
      if (!this.waltzBus || this.waltzBus.context !== ctx) {
        this.waltzBus = ctx.createGain();
        this.waltzBus.gain.setValueAtTime(1.0, ctx.currentTime);
        this.waltzBus.connect(this.ensureBgmOutputBus(ctx));
      }
      const now = ctx.currentTime;

      // Pure plucked steel-comb music-box tine + subtle glassy bell harmonic
      const fundamental = ctx.createOscillator();
      fundamental.type = 'sine';
      fundamental.frequency.setValueAtTime(freq, now);

      const octave = ctx.createOscillator();
      octave.type = 'sine';
      octave.frequency.setValueAtTime(freq * 2.0, now);

      const chime = ctx.createOscillator();
      chime.type = 'sine';
      chime.frequency.setValueAtTime(freq * 3.003, now);

      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, now);
      env.gain.linearRampToValueAtTime(Math.max(0.0001, amp), now + 0.004);
      env.gain.exponentialRampToValueAtTime(Math.max(0.0001, amp * 0.34), now + dur * 0.32);
      env.gain.exponentialRampToValueAtTime(0.0001, now + dur);

      const octGain = ctx.createGain();
      octGain.gain.setValueAtTime(0.0001, now);
      octGain.gain.linearRampToValueAtTime(Math.max(0.0001, amp * (isMelody ? 0.24 : 0.14)), now + 0.003);
      octGain.gain.exponentialRampToValueAtTime(0.0001, now + Math.min(0.45, dur * 0.45));

      const chimeGain = ctx.createGain();
      chimeGain.gain.setValueAtTime(0.0001, now);
      chimeGain.gain.linearRampToValueAtTime(Math.max(0.0001, amp * (isMelody ? 0.16 : 0.06)), now + 0.002);
      chimeGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.14);

      fundamental.connect(env);
      octave.connect(octGain);
      chime.connect(chimeGain);

      env.connect(this.waltzBus);
      octGain.connect(this.waltzBus);
      chimeGain.connect(this.waltzBus);

      fundamental.start(now);
      octave.start(now);
      chime.start(now);
      fundamental.stop(now + dur + 0.05);
      octave.stop(now + Math.min(0.5, dur * 0.5 + 0.04));
      chime.stop(now + 0.16);
    };

    const scheduleNext = () => {
      if (!this.carouselWaltzActive || this.waltzSessionId !== mySession) return;
      const elapsed = Date.now() - startAt;
      if (elapsed >= durationMs) {
        this.carouselWaltzActive = false;
        this.carouselWaltzTimer = null;
        onProgress?.(0);
        onComplete?.();
        this.scheduleAmbientPianoResume(1400);
        return;
      }

      const progress = elapsed / durationMs; // 0 -> 1
      const energy = Math.max(0, 1 - progress);
      onProgress?.(energy);

      // Authentic Ep 6 ("until it stops") mechanical wind-down in final 30%
      const windDown = progress > 0.7 ? (progress - 0.7) / 0.3 : 0; // 0 -> 1
      const pitchBend = 1.0 - windDown * windDown * 0.135; // haunting wistful spring droop
      const beatMs = Math.round(385 + windDown * windDown * 560);

      const ctx = this.getContext();
      if (ctx) {
        const beat = waltzBeats[stepIdx % waltzBeats.length];
        const fadeTail = 1.0 - windDown * 0.32;
        const waltzGain = this.gainScale() * miConfigRef.current.bodyAudio.carouselMusicVolume * fadeTail;

        if (waltzGain > 0.001) {
          const isDownbeat = stepIdx % 3 === 0;
          for (const cf of beat.comb) {
            playMusicBoxTine(
              ctx,
              cf * pitchBend,
              (isDownbeat ? 0.030 : 0.019) * waltzGain,
              isDownbeat ? 1.35 : 0.88,
              false,
            );
          }
          if (beat.mel > 0) {
            playMusicBoxTine(
              ctx,
              beat.mel * pitchBend,
              (isDownbeat ? 0.052 : 0.041) * waltzGain,
              isDownbeat ? 1.55 : 1.12,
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

  public stopCarouselWaltz(resumeAmbient = true): void {
    const wasActive = this.carouselWaltzActive;
    this.carouselWaltzActive = false;
    this.waltzSessionId++;
    if (this.carouselWaltzTimer !== null) {
      clearTimeout(this.carouselWaltzTimer);
      this.carouselWaltzTimer = null;
    }
    // Smoothly mute any still-ringing carousel tines or custom audio buffer so there is zero overlap
    const customSrc = this.customCarouselSource;
    this.customCarouselSource = null;
    if (this.waltzBus && this.ctx) {
      const bus = this.waltzBus;
      this.waltzBus = null;
      try {
        const now = this.ctx.currentTime;
        bus.gain.cancelScheduledValues(now);
        bus.gain.setValueAtTime(Math.max(0.0001, bus.gain.value), now);
        bus.gain.exponentialRampToValueAtTime(0.0001, now + 0.09);
        if (customSrc) {
          customSrc.stop(now + 0.105);
        }
      } catch {
        if (customSrc) {
          try {
            customSrc.stop();
          } catch {
            /* ignore */
          }
        }
      }
    } else if (customSrc) {
      try {
        customSrc.stop();
      } catch {
        /* ignore */
      }
    }
    if (resumeAmbient && wasActive) {
      this.scheduleAmbientPianoResume(1200);
    }
  }

  private scheduleAmbientPianoResume(delayMs: number): void {
    if (this.pianoResumeTimer !== null) {
      clearTimeout(this.pianoResumeTimer);
      this.pianoResumeTimer = null;
    }
    if (this.muted || !this.ambientMusicEnabled) return;
    this.pianoResumeTimer = window.setTimeout(() => {
      this.pianoResumeTimer = null;
      if (!this.muted && this.ambientMusicEnabled && !this.carouselWaltzActive && this.musicBoxTimer === null) {
        this.startAmbientPiano();
      }
    }, delayMs);
  }

  /** Gentle soft key-click while typing in the chat bar */
  public playKeyClick(charCode = 65): void {
    miVoiceBlips.playKeyClick(charCode);
  }

  /** Gentle tin-latch click & paper rustle when opening the garden mailbox (varied per open) */
  public playMailboxLatch(): void {
    const ctx = this.getContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const v = computeFoleyVariation('latch', this.latchIdx++, Math.random());

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(420 * v.pitchMul, now);
    osc.frequency.exponentialRampToValueAtTime(640 * v.pitchMul, now + 0.06 * v.durationMul);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.045 * v.gainMul * this.gainScale(), now + 0.008);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.14 * v.durationMul);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.16 * v.durationMul);
    this.playPaperPop();
  }

  /**
   * Project Carousel Ep 5 ("Untitled(you and me)") Default Ambient BGM —
   * Inspired by "A Home For Flowers (Empty)" — OMORI (G Major / E Minor, flowing 4/4 solo felt piano):
   * tender broken-chord left-hand arpeggios (`G -> Cmaj7 -> D -> Em7 -> Cmaj7 -> Bm7 -> Em7 -> D`)
   * beneath the wistful, fragile singing right-hand motif (`B–D–G–F#–E–D`, `E–G–B–A–G`, `E–G–B–D–C`, `B–A–G–E`)
   * with warm sustain wash and quiet empty-room breaths. Strictly mutually exclusive with Carousel 01!
   */
  public startAmbientPiano(): void {
    if (
      this.pianoTimer !== null ||
      this.customDefaultPlaying ||
      this.muted ||
      !this.ambientMusicEnabled ||
      this.carouselWaltzActive ||
      this.musicBoxTimer !== null
    ) {
      return;
    }
    if (this.pianoResumeTimer !== null) {
      clearTimeout(this.pianoResumeTimer);
      this.pianoResumeTimer = null;
    }

    // If user uploaded or bundled a custom Default Music track, play it seamlessly on pianoBus!
    if (this.customTracks.default_bgm.bytes) {
      const ctx = this.getContext();
      if (!ctx) return;
      this.customDefaultPlaying = true;
      const mySession = ++this.pianoSessionId;

      void this.decodeCustomSlot('default_bgm', ctx).then((buffer) => {
        if (
          this.pianoSessionId !== mySession ||
          this.muted ||
          !this.ambientMusicEnabled ||
          this.carouselWaltzActive ||
          this.musicBoxTimer !== null ||
          !this.ctx ||
          this.ctx !== ctx
        ) {
          if (this.pianoSessionId === mySession) {
            this.customDefaultPlaying = false;
          }
          return;
        }
        if (!buffer) {
          this.customDefaultPlaying = false;
          return;
        }

        const now = ctx.currentTime;
        const bus = ctx.createGain();
        bus.gain.setValueAtTime(0.0001, now);
        bus.gain.linearRampToValueAtTime(this.computeCustomDefaultGain(), now + 0.45);
        bus.connect(this.ensureBgmOutputBus(ctx));
        this.pianoBus = bus;
        this.pianoBarBus = null;

        const src = ctx.createBufferSource();
        src.buffer = buffer;
        src.loop = true;
        src.connect(bus);
        src.start(now);
        this.customDefaultSource = src;
      });
      return;
    }

    // 16-bar (64 quarter-note beats @ 545ms/beat ≈ 110 BPM) sparse, clean solo felt piano
    // Every 4 beats (`stepIdx % 4 === 0`) lifts the sustain pedal cleanly (damping the prior chord in 220ms)
    // so chords NEVER bleed muddily into each other!
    const steps: ReadonlyArray<{ lh?: number; rh?: number; amp: number; newChord?: boolean }> = [
      // Bar 1: G major — opening motif (B4 -> D5)
      { lh: 98.0, rh: 493.88, amp: 0.026, newChord: true }, // G2 + B4
      { lh: 146.83, amp: 0.015 },                           // D3
      { lh: 196.0, rh: 587.33, amp: 0.024 },                // G3 + D5
      { lh: 246.94, amp: 0.014 },                           // B3
      // Bar 2: Cmaj7 — (G5 -> F#5 -> E5 -> D5)
      { lh: 130.81, rh: 783.99, amp: 0.026, newChord: true }, // C3 + G5
      { lh: 196.0, rh: 739.99, amp: 0.021 },                  // G3 + F#5
      { lh: 246.94, rh: 659.25, amp: 0.022 },                 // B3 + E5
      { lh: 329.63, rh: 587.33, amp: 0.020 },                 // E4 + D5
      // Bar 3: D6 -> Em7 — (E5 -> G5 -> B5 -> A5)
      { lh: 146.83, rh: 659.25, amp: 0.025, newChord: true }, // D3 + E5
      { lh: 220.0, rh: 783.99, amp: 0.021 },                  // A3 + G5
      { lh: 293.66, rh: 987.77, amp: 0.024 },                 // D4 + B5
      { lh: 369.99, rh: 880.0, amp: 0.020 },                  // F#4 + A5
      // Bar 4: Em7 — open gentle settling on G5
      { lh: 82.41, rh: 783.99, amp: 0.025, newChord: true },  // E2 + G5
      { lh: 164.81, amp: 0.014 },                             // E3
      { lh: 196.0, amp: 0.013 },                              // G3
      { amp: 0 },                                             // quiet breath
      // Bar 5: Cmaj7 — second lyrical phrase (E5 -> G5 -> B5)
      { lh: 130.81, rh: 659.25, amp: 0.025, newChord: true }, // C3 + E5
      { lh: 196.0, amp: 0.014 },                              // G3
      { lh: 246.94, rh: 783.99, amp: 0.023 },                 // B3 + G5
      { lh: 329.63, rh: 987.77, amp: 0.024 },                 // E4 + B5
      // Bar 6: Bm7 — wistful reach (D5 -> C5 -> B4)
      { lh: 123.47, rh: 587.33, amp: 0.024, newChord: true }, // B2 + D5
      { lh: 185.0, amp: 0.014 },                              // F#3
      { lh: 246.94, rh: 523.25, amp: 0.022 },                 // B3 + C5
      { lh: 293.66, rh: 493.88, amp: 0.021 },                 // D4 + B4
      // Bar 7: Em7 — tender descent (A4 -> G4 -> E4)
      { lh: 82.41, rh: 440.0, amp: 0.024, newChord: true },   // E2 + A4
      { lh: 164.81, rh: 392.0, amp: 0.021 },                  // E3 + G4
      { lh: 196.0, rh: 329.63, amp: 0.022 },                  // G3 + E4
      { lh: 246.94, amp: 0.013 },                             // B3
      // Bar 8: quiet empty-room sustain breath
      { lh: 146.83, amp: 0.018, newChord: true },             // D3
      { lh: 220.0, amp: 0.012 },                              // A3
      { amp: 0 },                                             // silence
      { amp: 0 },                                             // silence
      // Bar 9: G/B — soft intimate return (D5 -> G5 -> A5)
      { lh: 123.47, rh: 587.33, amp: 0.024, newChord: true }, // B2 + D5
      { lh: 196.0, amp: 0.014 },                              // G3
      { lh: 246.94, rh: 783.99, amp: 0.023 },                 // B3 + G5
      { lh: 293.66, rh: 880.0, amp: 0.022 },                  // D4 + A5
      // Bar 10: Cmaj7 — floating stillness (B5 -> A5 -> G5)
      { lh: 130.81, rh: 987.77, amp: 0.025, newChord: true }, // C3 + B5
      { lh: 196.0, amp: 0.014 },                              // G3
      { lh: 246.94, rh: 880.0, amp: 0.022 },                  // B3 + A5
      { lh: 329.63, rh: 783.99, amp: 0.022 },                 // E4 + G5
      // Bar 11: Em7 — warm echo (F#5 -> E5 -> D5 -> B4)
      { lh: 82.41, rh: 739.99, amp: 0.024, newChord: true },  // E2 + F#5
      { lh: 164.81, rh: 659.25, amp: 0.022 },                 // E3 + E5
      { lh: 246.94, rh: 587.33, amp: 0.022 },                 // B3 + D5
      { lh: 293.66, rh: 493.88, amp: 0.020 },                 // D4 + B4
      // Bar 12: Am7 — gentle sigh (C5 -> B4 -> A4)
      { lh: 110.0, rh: 523.25, amp: 0.024, newChord: true },  // A2 + C5
      { lh: 164.81, amp: 0.014 },                             // E3
      { lh: 220.0, rh: 493.88, amp: 0.021 },                  // A3 + B4
      { lh: 261.63, rh: 440.0, amp: 0.020 },                  // C4 + A4
      // Bar 13: Cmaj7 — heartfelt resolution (G4 -> B4 -> D5 -> E5)
      { lh: 130.81, rh: 392.0, amp: 0.024, newChord: true },  // C3 + G4
      { lh: 196.0, rh: 493.88, amp: 0.020 },                  // G3 + B4
      { lh: 246.94, rh: 587.33, amp: 0.022 },                 // B3 + D5
      { lh: 329.63, rh: 659.25, amp: 0.023 },                 // E4 + E5
      // Bar 14: Dsus4 -> D — tender pause (D5 -> A4)
      { lh: 146.83, rh: 587.33, amp: 0.024, newChord: true }, // D3 + D5
      { lh: 220.0, amp: 0.014 },                              // A3
      { lh: 293.66, rh: 440.0, amp: 0.020 },                  // D4 + A4
      { lh: 369.99, amp: 0.013 },                             // F#4
      // Bar 15: Gmaj7 — home warmth (B4 -> G4)
      { lh: 98.0, rh: 493.88, amp: 0.024, newChord: true },   // G2 + B4
      { lh: 146.83, amp: 0.014 },                             // D3
      { lh: 196.0, rh: 392.0, amp: 0.021 },                   // G3 + G4
      { lh: 246.94, amp: 0.013 },                             // B3
      // Bar 16: quiet empty-room breath before cycling
      { lh: 98.0, amp: 0.017, newChord: true },               // G2
      { amp: 0 },                                             // silence
      { amp: 0 },                                             // silence
      { amp: 0 },                                             // silence
    ];

    const mySession = ++this.pianoSessionId;

    const ensurePianoBarBus = (ctx: AudioContext, liftPedal: boolean): GainNode => {
      if (!this.pianoBus || this.pianoBus.context !== ctx) {
        this.pianoBus = ctx.createGain();
        this.pianoBus.gain.setValueAtTime(1.0, ctx.currentTime);
        this.pianoBus.connect(this.ensureBgmOutputBus(ctx));
        this.pianoBarBus = null;
      }
      if (liftPedal || !this.pianoBarBus || this.pianoBarBus.context !== ctx) {
        if (this.pianoBarBus && this.pianoBarBus.context === ctx) {
          const oldBar = this.pianoBarBus;
          const now = ctx.currentTime;
          try {
            oldBar.gain.cancelScheduledValues(now);
            oldBar.gain.setValueAtTime(Math.max(0.0001, oldBar.gain.value), now);
            oldBar.gain.exponentialRampToValueAtTime(0.0001, now + 0.24);
          } catch {
            /* ignore */
          }
        }
        const nextBar = ctx.createGain();
        nextBar.gain.setValueAtTime(1.0, ctx.currentTime);
        nextBar.connect(this.pianoBus);
        this.pianoBarBus = nextBar;
      }
      return this.pianoBarBus;
    };

    const playFeltPianoVoice = (
      ctx: AudioContext,
      targetBus: GainNode,
      freq: number,
      amp: number,
      isMelody: boolean,
      delaySec = 0,
    ) => {
      if (
        this.pianoSessionId !== mySession ||
        this.musicBoxTimer !== null ||
        this.carouselWaltzActive
      ) {
        return;
      }
      const peak = amp * this.gainScale() * miConfigRef.current.bodyAudio.ambientDroneVolume;
      if (peak <= 0.0001) return;

      const now = ctx.currentTime + delaySec;
      const dur = isMelody ? 1.55 : 1.95;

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
      oscDetune.frequency.setValueAtTime(freq * 1.0011, now);
      oscHarm.type = 'triangle';
      oscHarm.frequency.setValueAtTime(freq * 2.0, now);

      // Soft warm felt-piano lowpass bloom
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(isMelody ? 1360 : 720, now);
      filter.frequency.exponentialRampToValueAtTime(isMelody ? 360 : 210, now + dur * 0.85);

      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(peak, now + (isMelody ? 0.018 : 0.028));
      gain.gain.exponentialRampToValueAtTime(peak * 0.36, now + dur * 0.44);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + dur);

      detuneGain.gain.value = 0.42;
      harmGain.gain.value = isMelody ? 0.15 : 0.09;

      oscMain.connect(filter);
      oscDetune.connect(detuneGain);
      detuneGain.connect(filter);
      oscHarm.connect(harmGain);
      harmGain.connect(filter);
      filter.connect(gain);
      gain.connect(targetBus);

      oscMain.start(now);
      oscDetune.start(now);
      oscHarm.start(now);
      oscMain.stop(now + dur + 0.06);
      oscDetune.stop(now + dur + 0.06);
      oscHarm.stop(now + dur + 0.06);
    };

    const tick = () => {
      if (
        this.muted ||
        !this.ambientMusicEnabled ||
        this.pianoSessionId !== mySession ||
        this.carouselWaltzActive ||
        this.musicBoxTimer !== null
      ) {
        this.stopAmbientPiano();
        return;
      }
      const step = steps[this.pianoStep % steps.length];
      this.pianoStep++;
      if (step.amp <= 0) return;

      const ctx = this.getContext();
      if (!ctx) return;
      const barBus = ensurePianoBarBus(ctx, Boolean(step.newChord));

      if (step.lh) {
        playFeltPianoVoice(ctx, barBus, step.lh, step.amp * 0.82, false, 0);
      }
      if (step.rh) {
        playFeltPianoVoice(ctx, barBus, step.rh, step.amp * 1.18, true, 0.010);
      }
    };

    tick();
    this.pianoTimer = window.setInterval(tick, 545);
  }

  public stopAmbientPiano(): void {
    this.pianoSessionId++;
    this.customDefaultPlaying = false;
    if (this.pianoTimer !== null) {
      clearInterval(this.pianoTimer);
      this.pianoTimer = null;
    }
    if (this.pianoResumeTimer !== null) {
      clearTimeout(this.pianoResumeTimer);
      this.pianoResumeTimer = null;
    }
    // Immediately damp any ringing piano notes or custom audio buffer so ambient & carousel NEVER collide!
    const customSrc = this.customDefaultSource;
    this.customDefaultSource = null;
    if (this.pianoBus && this.ctx) {
      const bus = this.pianoBus;
      this.pianoBus = null;
      this.pianoBarBus = null;
      try {
        const now = this.ctx.currentTime;
        bus.gain.cancelScheduledValues(now);
        bus.gain.setValueAtTime(Math.max(0.0001, bus.gain.value), now);
        bus.gain.exponentialRampToValueAtTime(0.0001, now + 0.08);
        if (customSrc) {
          customSrc.stop(now + 0.095);
        }
      } catch {
        if (customSrc) {
          try {
            customSrc.stop();
          } catch {
            /* ignore */
          }
        }
      }
    } else if (customSrc) {
      try {
        customSrc.stop();
      } catch {
        /* ignore */
      }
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

// Immediately terminate any previous HMR instance's timers so two tracks can NEVER collide!
const _gSound = globalThis as GlobalWithSoundCleanup;
if (typeof _gSound[GLOBAL_SOUND_CLEANUP_KEY] === 'function') {
  try {
    _gSound[GLOBAL_SOUND_CLEANUP_KEY]!();
  } catch {
    /* ignore cleanup errors */
  }
}

// If this browser tab was opened BEFORE the HMR cleanup guard existed (so old un-tracked timers
// from earlier Vite hot reloads are still playing underneath), flush the tab cleanly ONCE!
if (typeof window !== 'undefined' && typeof performance !== 'undefined') {
  if (!_gSound[GLOBAL_CLEAN_BOOT_KEY]) {
    if (performance.now() > 8000) {
      window.location.reload();
    } else {
      _gSound[GLOBAL_CLEAN_BOOT_KEY] = true;
    }
  }
}

export const soundEngine = new SoundEngine();
_gSound[GLOBAL_SOUND_CLEANUP_KEY] = () => soundEngine.disposeAllMusic();

if (typeof import.meta !== 'undefined' && (import.meta as unknown as { hot?: { dispose: (fn: () => void) => void } }).hot) {
  (import.meta as unknown as { hot: { dispose: (fn: () => void) => void } }).hot.dispose(() => {
    soundEngine.disposeAllMusic();
  });
}
