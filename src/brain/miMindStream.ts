/**
 * Mi Real Grounded Thought Stream, Mood Trail & Status Pill Synthesizer (`miMindStream.ts`)
 * -----------------------------------------------------------------------------------------
 * Every entry in the stream is generated from Mi's real live cognitive events:
 *  - [SEE]    First-person CLIP glances, newly spotted objects, user drawings
 *  - [HEAR]   Semantic Ears (BGE/MiniLM) intent/tone recognition & user speech
 *  - [MEM]    Tier B3 Episodic recall, taught drawing/nickname storage, online learning
 *  - [FEEL]   Affective 4D mood transitions, butterfly/touch reactions
 *  - [DECIDE] Tier B2 / Embodied MoE autonomous action choices
 *
 * Also maintains a 12-point real Mood Compass trail (Valence X vs Arousal Y),
 * input pulse timestamps for the Brain Flow visualizer, and the Grounded Top-Right
 * Thought Pill resolver (eliminating vague filler strings).
 */

import { useEffect, useState } from 'react';
import type { CompanionMood, MiHeldProp } from '../types';
import type {
  ClipInterpretationItem,
  PrimaryAttentionFocus,
} from './miFirstPersonVision';
import type { WorldObjectPerception } from './miWorldModel';

export type ThoughtTag = 'SEE' | 'HEAR' | 'MEM' | 'FEEL' | 'DECIDE' | 'SURPRISE';

export interface ThoughtStreamEntry {
  id: number;
  ts: number;
  tag: ThoughtTag;
  text: string;
  detail?: string;
  isLlmReflection?: boolean;
}

export interface MoodTrailPoint {
  valence: number; // -1..+1
  arousal: number; // 0..1
  ts: number;
}

export interface InputPulseState {
  ears: number;
  eyes: number;
  world: number;
  drives: number;
  memory: number;
  surprise: number;
  voice: number;
}

export interface RecalledMemoryItem {
  id: string;
  label: string;
  text: string;
  relevancePct: number;
  ts: number;
}

export interface EpisodicPulseEvent {
  kind: 'learned' | 'recalled';
  label: string;
  ts: number;
}

export interface GroundedPillBadge {
  category: string;
  detail: string;
}

export interface MinimalStatusPill {
  label: string;
  category: string;
  active: boolean;
}

export interface GroundedPillInput {
  isThinking: boolean;
  isDrawing: boolean;
  isWindingCarousel: boolean;
  isSwingingNet: boolean;
  carouselSpinning: boolean;
  carouselTimeLeftSec: number;
  isSitting: boolean;
  isWalking: boolean;
  isNapping: boolean;
  heldProp: MiHeldProp;
  butterflyPerchOnMi: 'none' | 'hat' | 'hand';
  hasCaughtButterfly: boolean;
  caughtButterflyGrey: number;
  mood: CompanionMood;
  primaryFocus: PrimaryAttentionFocus | null;
  topClip: ClipInterpretationItem | null;
  perceivedObjects: WorldObjectPerception[];
  recentTaughtLabel: string | null;
  autonomousActivityLabel?: string | null;
  autonomousActivityCategory?: string | null;
  /** Live Avatar/Hug social presence override (e.g. "Hugging you", "Making eye contact", "Looking at you"). */
  socialPresenceLabel?: string | null;
  socialPresenceCategory?: string | null;
  /** When explicitly `false`, all butterfly-related status pills are suppressed. */
  butterfliesPresent?: boolean;
}

export interface MindStreamSnapshot {
  thoughts: ThoughtStreamEntry[];
  moodTrail: MoodTrailPoint[];
  pulses: InputPulseState;
  earsCaption: string;
  episodicPulse: EpisodicPulseEvent | null;
  deepReflectionEnabled: boolean;
  lastNotableEventAt: number;
  lastNotableEventText: string;
  recalledMemories: RecalledMemoryItem[];
  currentThought: string;
  currentThoughtAt: number;
  lastKvCacheHit: boolean | null;
  lastPromptMs: number | null;
  embeddingSource: 'ears' | 'eyes' | 'cortex' | 'idle';
  embeddingDim: number;
  embeddingUpdatedAt: number;
}

const MAX_THOUGHTS = 40;
const MAX_MOOD_TRAIL = 12;
const MAX_RECALLED_MEMORIES = 6;
export const EMBEDDING_SPECTRUM_BINS = 64;

function formatDistDir(distance: number, dir: string): string {
  const d = Number.isFinite(distance) ? `${distance.toFixed(1)}m` : '';
  return d ? `(${d} ${dir})` : `(${dir})`;
}

/**
 * Pure Minimal Whisper-Soft Top Status Pill resolver.
 * Never outputs raw metric distances like "(2.0m ahead)" or "(18s left)".
 * Produces calm, gentle, storybook-authentic phrases for the top HUD pill.
 */
export function formatMinimalStatusPill(input: GroundedPillInput): MinimalStatusPill {
  if (input.isThinking) {
    return { label: 'Thinking quietly', category: 'Thinking', active: true };
  }
  if (input.socialPresenceLabel) {
    return {
      label: input.socialPresenceLabel,
      category: input.socialPresenceCategory || 'Together',
      active: true,
    };
  }
  if (input.isWindingCarousel) {
    return { label: 'Winding the carousel', category: 'Playing', active: true };
  }
  const allowButterflies = input.butterfliesPresent !== false;
  if (
    input.autonomousActivityLabel &&
    (allowButterflies || !/butterfl/i.test(input.autonomousActivityLabel))
  ) {
    return {
      label: input.autonomousActivityLabel,
      category: input.autonomousActivityCategory || 'Playing',
      active: true,
    };
  }
  if (input.isDrawing) {
    return {
      label: input.recentTaughtLabel
        ? `Sketching "${input.recentTaughtLabel}"`
        : 'Sketching in ink',
      category: 'Drawing',
      active: true,
    };
  }
  if (allowButterflies && input.isSwingingNet) {
    return { label: 'Chasing a butterfly', category: 'Playing', active: true };
  }
  if (allowButterflies && input.butterflyPerchOnMi === 'hat') {
    return { label: 'Butterfly resting on her head', category: 'Watching', active: true };
  }
  if (allowButterflies && input.butterflyPerchOnMi === 'hand') {
    return { label: 'Butterfly on her hand', category: 'Watching', active: true };
  }
  if (allowButterflies && input.hasCaughtButterfly) {
    return input.caughtButterflyGrey > 0.45
      ? { label: 'Worrying over the butterfly', category: 'Worrying', active: true }
      : { label: 'Watching the butterfly', category: 'Watching', active: true };
  }
  if (input.carouselSpinning) {
    return {
      label: input.isSitting ? 'Listening from the bench' : 'Listening to the carousel',
      category: 'Listening',
      active: true,
    };
  }
  if (input.isSitting && input.heldProp === 'tea') {
    return { label: 'Sipping warm tea', category: 'Resting', active: false };
  }
  if (input.heldProp === 'watering_can') {
    return { label: 'Watering the clearing', category: 'Tending', active: true };
  }
  if (input.heldProp === 'tea') {
    return { label: 'Holding warm tea', category: 'Resting', active: false };
  }
  if (input.isNapping || input.mood === 'sleepy') {
    return {
      label: input.isSitting ? 'Dozing on the bench' : 'Feeling drowsy',
      category: 'Resting',
      active: false,
    };
  }

  if (input.primaryFocus) {
    const f = input.primaryFocus;
    const lowerLabel = f.label.toLowerCase();
    const isButterflyFocus = f.category === 'creature' || lowerLabel.includes('butterfl');
    if (isButterflyFocus) {
      if (allowButterflies) {
        return { label: 'Watching the butterflies', category: 'Watching', active: true };
      }
      // Fall through cleanly when butterflies are disabled so ghost butterfly thoughts never show
    } else if (f.category === 'drawing') {
      return {
        label: f.isTaught ? `Looking at "${f.label}"` : 'Looking at the sketch',
        category: 'Remembering',
        active: true,
      };
    } else if (f.taughtNickname) {
      return {
        label: `Looking at "${f.taughtNickname}"`,
        category: 'Watching',
        active: false,
      };
    } else {
      const cleanName = f.canonicalName.replace(/^the\s+/i, '').toLowerCase();
      if (input.isWalking) {
        return { label: `Wandering to the ${cleanName}`, category: 'Walking', active: true };
      }
      if (input.isSitting) {
        return { label: 'Resting on the bench', category: 'Resting', active: false };
      }
      return { label: `Watching the ${cleanName}`, category: 'Watching', active: false };
    }
  }

  if (input.isSitting) {
    return { label: 'Resting on the bench', category: 'Resting', active: false };
  }
  if (input.isWalking) {
    return { label: 'Wandering the clearing', category: 'Walking', active: true };
  }
  if (input.topClip && input.topClip.score >= 0.25 && input.topClip.isUserTaught) {
    return { label: `Remembering "${input.topClip.label}"`, category: 'Remembering', active: true };
  }

  return { label: 'Quiet in the clearing', category: 'Observing', active: false };
}

/**
 * Pure Grounded Top-Right Thought Pill resolver.
 * Always grounds Mi's status in a concrete 3D world object, taught memory, CLIP sight,
 * or live physical interaction — never vague filler like "Enjoying the paper world".
 */
export function buildGroundedStatusPill(input: GroundedPillInput): GroundedPillBadge {
  if (input.isThinking) {
    if (input.primaryFocus) {
      return {
        category: 'Thinking',
        detail: `Mulling over ${input.primaryFocus.label}`,
      };
    }
    return { category: 'Thinking', detail: 'Weighing what to say next' };
  }

  if (input.socialPresenceLabel) {
    return {
      category: input.socialPresenceCategory || 'Together',
      detail: input.socialPresenceLabel,
    };
  }

  if (input.isWindingCarousel) {
    return { category: 'Playing', detail: 'Winding the striped carousel crank' };
  }

  const allowButterflies = input.butterfliesPresent !== false;

  if (
    input.autonomousActivityLabel &&
    (allowButterflies || !/butterfl/i.test(input.autonomousActivityLabel))
  ) {
    return {
      category: input.autonomousActivityCategory || 'Playing',
      detail: input.autonomousActivityLabel,
    };
  }

  if (input.isDrawing) {
    return {
      category: 'Drawing',
      detail: input.recentTaughtLabel
        ? `Sketching "${input.recentTaughtLabel}" in ink`
        : 'Sketching fresh ink lines',
    };
  }

  if (allowButterflies && input.isSwingingNet) {
    return { category: 'Playing', detail: 'Reaching for a fluttering butterfly' };
  }

  if (allowButterflies && input.butterflyPerchOnMi === 'hat') {
    return { category: 'Watching', detail: 'Butterfly resting softly on her head' };
  }

  if (allowButterflies && input.butterflyPerchOnMi === 'hand') {
    return { category: 'Watching', detail: 'Butterfly perched on her outstretched hand' };
  }

  if (allowButterflies && input.hasCaughtButterfly) {
    return input.caughtButterflyGrey > 0.45
      ? { category: 'Worrying', detail: 'Caught butterfly fading grey in the net' }
      : { category: 'Watching', detail: 'Inspecting the butterfly up close' };
  }

  if (input.carouselSpinning) {
    const sec = Math.max(1, Math.round(input.carouselTimeLeftSec));
    return {
      category: 'Listening',
      detail: input.isSitting
        ? `Carousel waltz from the bench (${sec}s left)`
        : `Carousel music (${sec}s left)`,
    };
  }

  if (input.isSitting && input.heldProp === 'tea') {
    return { category: 'Resting', detail: 'Sipping warm tea on the park bench' };
  }

  if (input.heldProp === 'watering_can') {
    return { category: 'Tending', detail: 'Watering the flower patch' };
  }

  if (input.heldProp === 'tea') {
    return { category: 'Resting', detail: 'Carrying warm teacup across the clearing' };
  }

  if (input.isNapping || input.mood === 'sleepy') {
    return {
      category: 'Resting',
      detail: input.isSitting
        ? 'Dozing gently on the wooden bench'
        : 'Feeling drowsy under the paper sky',
    };
  }

  // Grounded attention on a user-taught drawing or nicknamed world object
  if (input.primaryFocus) {
    const f = input.primaryFocus;
    const isButterflyFocus =
      f.category === 'creature' || f.label.toLowerCase().includes('butterfl');
    if (isButterflyFocus && !allowButterflies) {
      // Skip phantom butterfly focus when butterflies are absent
    } else {
      const loc = formatDistDir(f.distance, f.relativeDir);

      if (f.category === 'drawing') {
        return {
          category: 'Remembering',
          detail: f.isTaught
            ? `Your "${f.label}" sketch ${loc}`
            : `Sketch of "${f.label}" ${loc}`,
        };
      }

      if (f.category === 'creature') {
        return {
          category: 'Watching',
          detail: `${f.label} ${loc}`,
        };
      }

      if (f.taughtNickname) {
        return {
          category: 'Thinking',
          detail: `Wondering about "${f.taughtNickname}" ${loc}`,
        };
      }

      if (input.isWalking) {
        return {
          category: 'Heading',
          detail: `Walking toward ${f.label} ${loc}`,
        };
      }

      if (input.isSitting) {
        return {
          category: 'Watching',
          detail: `Observing ${f.label} from bench ${loc}`,
        };
      }

      return {
        category: 'Watching',
        detail: `${f.label} ${loc}`,
      };
    }
  }

  // Fallback to live CLIP interpretation or nearest perceived 3D object
  if (input.topClip && input.topClip.score >= 0.22) {
    return {
      category: input.topClip.isUserTaught ? 'Remembering' : 'Noticing',
      detail: `${input.topClip.label} (${Math.round(input.topClip.score * 100)}% sight)`,
    };
  }

  const nearest = input.perceivedObjects[0];
  if (nearest) {
    const name = nearest.taughtNickname
      ? `"${nearest.taughtNickname}" (${nearest.canonicalName})`
      : nearest.canonicalName;
    return {
      category: input.isWalking ? 'Heading' : 'Noticing',
      detail: `${name} ${formatDistDir(nearest.distance, nearest.relativeDir)}`,
    };
  }

  return { category: 'Observing', detail: 'Scanning the quiet clearing' };
}

class MiMindStreamManager {
  private listeners = new Set<() => void>();
  private nextId = 1;
  private thoughts: ThoughtStreamEntry[] = [];
  private moodTrail: MoodTrailPoint[] = [];
  private pulses: InputPulseState = {
    ears: Date.now(),
    eyes: Date.now(),
    world: Date.now(),
    drives: Date.now(),
    memory: 0,
    surprise: 0,
    voice: 0,
  };
  private earsCaption = 'scanning clearing';
  private episodicPulse: EpisodicPulseEvent | null = null;
  private deepReflectionEnabled = false;
  private lastNotableEventAt = 0;
  private lastNotableEventText = '';
  private lastThoughtDedupKey = '';
  private lastThoughtDedupAt = 0;
  private recalledMemories: RecalledMemoryItem[] = [];
  private currentThought = 'Quietly taking in the sketchbook clearing.';
  private currentThoughtAt = Date.now();
  private lastKvCacheHit: boolean | null = null;
  private lastPromptMs: number | null = null;
  private embeddingSpectrum = new Float32Array(EMBEDDING_SPECTRUM_BINS);
  private embeddingSource: 'ears' | 'eyes' | 'cortex' | 'idle' = 'idle';
  private embeddingDim = 128;
  private embeddingUpdatedAt = 0;
  private snapshotCache: MindStreamSnapshot | null = null;

  constructor() {
    this.pushThought(
      'FEEL',
      'Woke up in the paper clearing, scanning nearby landmarks.',
      'startup',
      false,
    );
  }

  public subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  private emit(): void {
    this.snapshotCache = {
      thoughts: [...this.thoughts],
      moodTrail: [...this.moodTrail],
      pulses: { ...this.pulses },
      earsCaption: this.earsCaption,
      episodicPulse: this.episodicPulse ? { ...this.episodicPulse } : null,
      deepReflectionEnabled: this.deepReflectionEnabled,
      lastNotableEventAt: this.lastNotableEventAt,
      lastNotableEventText: this.lastNotableEventText,
      recalledMemories: [...this.recalledMemories],
      currentThought: this.currentThought,
      currentThoughtAt: this.currentThoughtAt,
      lastKvCacheHit: this.lastKvCacheHit,
      lastPromptMs: this.lastPromptMs,
      embeddingSource: this.embeddingSource,
      embeddingDim: this.embeddingDim,
      embeddingUpdatedAt: this.embeddingUpdatedAt,
    };
    this.listeners.forEach((fn) => fn());
  }

  public getSnapshot(): MindStreamSnapshot {
    if (!this.snapshotCache) this.emit();
    return this.snapshotCache!;
  }

  public setDeepReflectionEnabled(enabled: boolean): void {
    if (this.deepReflectionEnabled === enabled) return;
    this.deepReflectionEnabled = enabled;
    this.emit();
  }

  public isDeepReflectionEnabled(): boolean {
    return this.deepReflectionEnabled;
  }

  public pulseInput(channel: keyof InputPulseState): void {
    this.pulses[channel] = Date.now();
    this.snapshotCache = null;
    if (this.listeners.size > 0) this.emit();
  }

  /**
   * Downsamples a live 768-dim (or arbitrary length) embedding vector in-place into the
   * pre-allocated 64-bin spectrum buffer for zero-allocation Canvas2D waveform rendering.
   */
  public recordEmbeddingVector(
    vec: ArrayLike<number> | null | undefined,
    source: 'ears' | 'eyes' | 'cortex',
    reportedDim?: number,
  ): void {
    if (!vec || vec.length === 0) return;
    const len = vec.length;
    const bins = this.embeddingSpectrum.length;
    const stride = len / bins;
    let peak = 0.0001;
    for (let i = 0; i < bins; i++) {
      const start = Math.floor(i * stride);
      const end = Math.max(start + 1, Math.min(len, Math.floor((i + 1) * stride)));
      let sum = 0;
      for (let j = start; j < end; j++) {
        const val = vec[j];
        if (Number.isFinite(val)) sum += val;
      }
      const avg = sum / (end - start);
      this.embeddingSpectrum[i] = avg;
      const abs = Math.abs(avg);
      if (abs > peak) peak = abs;
    }
    const invPeak = 1 / peak;
    for (let i = 0; i < bins; i++) {
      this.embeddingSpectrum[i] = Math.max(-1, Math.min(1, this.embeddingSpectrum[i] * invPeak));
    }
    this.embeddingSource = source;
    this.embeddingDim = reportedDim ?? len;
    this.embeddingUpdatedAt = Date.now();
    this.snapshotCache = null;
    if (this.listeners.size > 0) this.emit();
  }

  /** Direct read-only view of the pre-allocated 64-bin embedding spectrum (zero allocations). */
  public getEmbeddingSpectrum(): {
    bins: Float32Array;
    source: 'ears' | 'eyes' | 'cortex' | 'idle';
    dim: number;
    updatedAt: number;
  } {
    return {
      bins: this.embeddingSpectrum,
      source: this.embeddingSource,
      dim: this.embeddingDim,
      updatedAt: this.embeddingUpdatedAt,
    };
  }

  public setEarsCaption(caption: string): void {
    const clean = caption.trim().slice(0, 48);
    if (clean) this.earsCaption = clean;
    this.pulses.ears = Date.now();
    this.snapshotCache = null;
    if (this.listeners.size > 0) this.emit();
  }

  public recordEpisodicPulse(kind: 'learned' | 'recalled', label: string): void {
    const now = Date.now();
    this.episodicPulse = { kind, label, ts: now };
    this.pulses.memory = now;
    this.emit();
  }

  public recordRecalledMemories(
    items: Array<{ id?: string; label: string; text: string; relevancePct: number }>,
  ): void {
    if (!items || items.length === 0) return;
    const now = Date.now();
    const mapped: RecalledMemoryItem[] = items
      .filter((it) => it.text.trim().length > 0)
      .slice(0, MAX_RECALLED_MEMORIES)
      .map((it, idx) => ({
        id: it.id || `mem_${now}_${idx}`,
        label: it.label.trim() || 'memory',
        text: it.text.trim(),
        relevancePct: Math.max(0, Math.min(100, Math.round(it.relevancePct))),
        ts: now,
      }));
    if (mapped.length === 0) return;
    this.recalledMemories = mapped;
    this.pulses.memory = now;
    this.emit();
  }

  public recordCurrentThought(thought: string): void {
    const clean = thought.trim();
    if (!clean) return;
    this.currentThought = clean;
    this.currentThoughtAt = Date.now();
    this.emit();
  }

  public recordVoiceReply(opts?: { kvCacheHit?: boolean | null; promptMs?: number | null }): void {
    const now = Date.now();
    this.pulses.voice = now;
    if (opts?.kvCacheHit !== undefined) {
      this.lastKvCacheHit = opts.kvCacheHit;
    }
    if (opts?.promptMs !== undefined) {
      this.lastPromptMs = opts.promptMs;
    }
    this.emit();
  }

  public recordMoodPoint(valence: number, arousal: number): void {
    const now = Date.now();
    const last = this.moodTrail[this.moodTrail.length - 1];
    if (
      last &&
      now - last.ts < 1400 &&
      Math.abs(last.valence - valence) < 0.03 &&
      Math.abs(last.arousal - arousal) < 0.03
    ) {
      return;
    }
    this.moodTrail.push({
      valence: Math.max(-1, Math.min(1, valence)),
      arousal: Math.max(0, Math.min(1, arousal)),
      ts: now,
    });
    if (this.moodTrail.length > MAX_MOOD_TRAIL) {
      this.moodTrail.splice(0, this.moodTrail.length - MAX_MOOD_TRAIL);
    }
    this.pulses.drives = now;
    this.snapshotCache = null;
    if (this.listeners.size > 0) this.emit();
  }

  public pushThought(
    tag: ThoughtTag,
    text: string,
    detail?: string,
    notable = true,
    isLlmReflection = false,
  ): void {
    const clean = text.trim();
    if (!clean) return;
    const now = Date.now();
    const dedupKey = `${tag}:${clean}`;
    if (dedupKey === this.lastThoughtDedupKey && now - this.lastThoughtDedupAt < 3500) {
      return;
    }
    this.lastThoughtDedupKey = dedupKey;
    this.lastThoughtDedupAt = now;

    this.thoughts.push({
      id: this.nextId++,
      ts: now,
      tag,
      text: clean,
      detail,
      isLlmReflection,
    });
    if (this.thoughts.length > MAX_THOUGHTS) {
      this.thoughts.splice(0, this.thoughts.length - MAX_THOUGHTS);
    }
    if (notable && !isLlmReflection) {
      this.lastNotableEventAt = now;
      this.lastNotableEventText = clean;
    }
    if (isLlmReflection || detail === 'inner_thought') {
      this.currentThought = clean;
      this.currentThoughtAt = now;
    }
    if (tag === 'SEE') this.pulses.eyes = now;
    if (tag === 'HEAR') this.pulses.ears = now;
    if (tag === 'MEM') this.pulses.memory = now;
    if (tag === 'DECIDE') this.pulses.world = now;
    if (tag === 'FEEL') this.pulses.drives = now;
    if (tag === 'SURPRISE') {
      this.pulses.eyes = now;
      this.pulses.surprise = now;
      this.pulses.drives = now;
    }
    this.emit();
  }

  public clearThoughtIfMatching(pattern: RegExp, replacement = 'Taking in the meadow'): void {
    let changed = false;
    if (this.currentThought && pattern.test(this.currentThought)) {
      this.currentThought = replacement;
      this.currentThoughtAt = Date.now();
      changed = true;
    }
    if (this.lastNotableEventText && pattern.test(this.lastNotableEventText)) {
      this.lastNotableEventText = replacement;
      changed = true;
    }
    if (changed) {
      this.emit();
    }
  }

  public clearThoughts(): void {
    this.thoughts = [];
    this.emit();
  }
}

export const miMindStream = new MiMindStreamManager();

export function useMindStream(): MindStreamSnapshot {
  const [snap, setSnap] = useState<MindStreamSnapshot>(() =>
    miMindStream.getSnapshot(),
  );
  useEffect(() => {
    setSnap(miMindStream.getSnapshot());
    return miMindStream.subscribe(() => {
      setSnap(miMindStream.getSnapshot());
    });
  }, []);
  return snap;
}
