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
}

const MAX_THOUGHTS = 40;
const MAX_MOOD_TRAIL = 12;

function formatDistDir(distance: number, dir: string): string {
  const d = Number.isFinite(distance) ? `${distance.toFixed(1)}m` : '';
  return d ? `(${d} ${dir})` : `(${dir})`;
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

  if (input.isWindingCarousel) {
    return { category: 'Playing', detail: 'Winding the striped carousel crank' };
  }

  if (input.isDrawing) {
    return {
      category: 'Drawing',
      detail: input.recentTaughtLabel
        ? `Sketching "${input.recentTaughtLabel}" in ink`
        : 'Sketching fresh ink lines',
    };
  }

  if (input.isSwingingNet) {
    return { category: 'Playing', detail: 'Reaching for a fluttering butterfly' };
  }

  if (input.butterflyPerchOnMi === 'hat') {
    return { category: 'Watching', detail: 'Butterfly resting softly on her beret' };
  }

  if (input.butterflyPerchOnMi === 'hand') {
    return { category: 'Watching', detail: 'Butterfly perched on her outstretched hand' };
  }

  if (input.hasCaughtButterfly) {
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
  };
  private earsCaption = 'scanning clearing';
  private episodicPulse: EpisodicPulseEvent | null = null;
  private deepReflectionEnabled = false;
  private lastNotableEventAt = 0;
  private lastNotableEventText = '';
  private lastThoughtDedupKey = '';
  private lastThoughtDedupAt = 0;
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

  public setEarsCaption(caption: string): void {
    const clean = caption.trim().slice(0, 48);
    if (clean) this.earsCaption = clean;
    this.pulses.ears = Date.now();
    this.snapshotCache = null;
    if (this.listeners.size > 0) this.emit();
  }

  public recordEpisodicPulse(kind: 'learned' | 'recalled', label: string): void {
    this.episodicPulse = { kind, label, ts: Date.now() };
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
    if (tag === 'SEE') this.pulses.eyes = now;
    if (tag === 'HEAR') this.pulses.ears = now;
    if (tag === 'DECIDE') this.pulses.world = now;
    if (tag === 'FEEL') this.pulses.drives = now;
    if (tag === 'SURPRISE') {
      this.pulses.eyes = now;
      this.pulses.drives = now;
    }
    this.emit();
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
