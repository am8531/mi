/**
 * Unified Live Sensory & World Packet (`miSensoryContext.ts`)
 * -----------------------------------------------------------
 * Builds a compact ~180–280 token live context snapshot combining:
 *   1. Senses & Slot 2 (top 3–4 semantically recalled memories + Slot 2 multimodal
 *      image/audio/text impressions + sensory events from the last ~60s)
 *   2. Body & 3D World Awareness (sky/time phase, current activity, nearby props
 *      within 5m, User Avatar presence/distance/posture/recent gesture)
 *   3. Internal Brain State (human-readable drive summary + dominant MoE facet)
 *
 * Pure formatting helpers (`buildSensoryWorldPacket`, `summarizeDrivesReadable`,
 * `resolveDominantMoeFacet`, `resolveSkyPhaseLabel`) have zero DOM/WebGL imports
 * and are unit-tested directly via `node:test`.
 */

import type { GardenWeather, TimeOfDay } from '../types';
import type { CortexMoeTrait } from './miBuiltInCortex';
import type { WorkerHomeostaticDrives } from './miBrainWorkerKernel';
import { estimateTokenCount } from './voicePromptAndParser';

export type SensoryEventKind =
  | 'touch_caress'
  | 'touch_poke'
  | 'chimes'
  | 'sketch'
  | 'vision'
  | 'audio'
  | 'avatar_gesture'
  | 'hug'
  | 'ball'
  | 'world';

export interface SensoryEventRecord {
  id: number;
  kind: SensoryEventKind;
  description: string;
  ts: number;
}

export interface Slot2ImpressionRecord {
  modality: 'image' | 'audio' | 'text';
  summary: string;
  ts: number;
}

export type SkyPhaseLabel =
  | 'Dawn'
  | 'Daylight'
  | 'Sunset'
  | 'Twilight'
  | 'Starry Night'
  | 'Rain';

export type DominantMoeFacet =
  | 'cozy_gentle'
  | 'shy_tsundere'
  | 'playful_artistic'
  | 'dreamy_reflective';

export interface LiveAvatarWorldSnapshot {
  present: boolean;
  distanceM: number | null;
  posture: 'standing' | 'sitting on bench' | 'sitting on blanket' | 'walking';
  recentGesture: string | null;
}

export interface LiveWorldContextSnapshot {
  skyPhase: SkyPhaseLabel;
  miActivity: string;
  nearbyPropsWithin5m: string[];
  avatar: LiveAvatarWorldSnapshot;
  updatedAt: number;
}

export interface SensoryWorldPacketInput {
  skyPhase: SkyPhaseLabel;
  miActivity: string;
  nearbyPropsWithin5m: readonly string[];
  avatar: LiveAvatarWorldSnapshot;
  recalledMemories: readonly string[];
  slot2Impressions?: readonly string[];
  recentSensoryEvents: readonly SensoryEventRecord[];
  drives: Partial<WorkerHomeostaticDrives>;
  moeTraits?: Partial<Record<CortexMoeTrait, number>>;
  grudgeScore?: number;
  nowMs?: number;
  sensoryWindowMs?: number;
  maxChars?: number;
}

export interface SensoryWorldPacketOutput {
  text: string;
  approxTokens: number;
  recalledMemories: string[];
  recentEvents: string[];
  driveSummary: string;
  dominantFacet: DominantMoeFacet;
}

const DEFAULT_SENSORY_WINDOW_MS = 60_000;
const DEFAULT_MAX_PACKET_CHARS = 1040; // ~240–265 tokens (strictly within 180–280 token budget)

function cleanLine(text: string, maxChars: number): string {
  const normalized = (text || '').replace(/[\r\n]+/g, ' ').replace(/\s+/g, ' ').trim();
  if (!normalized) return '';
  return normalized.length <= maxChars
    ? normalized
    : `${normalized.slice(0, Math.max(8, maxChars - 1)).trim()}…`;
}

export function resolveSkyPhaseLabel(
  timeOfDay: TimeOfDay | string,
  weather: GardenWeather | string,
  skyPreset?: string,
): SkyPhaseLabel {
  if (weather === 'drizzle') return 'Rain';
  if (skyPreset === 'night') return 'Starry Night';
  if (timeOfDay === 'twilight') return 'Twilight';
  if (timeOfDay === 'golden') return 'Sunset';
  if (skyPreset === 'dream') return 'Dawn';
  return 'Daylight';
}

function bucketDriveLevel(val: number | undefined, mode: 'standard' | 'energy' | 'grudge'): string {
  const v = typeof val === 'number' && Number.isFinite(val) ? Math.max(0, Math.min(1, val)) : 0.5;
  if (mode === 'grudge') {
    if (v < 0.14) return 'none';
    if (v < 0.38) return 'mild';
    if (v < 0.68) return 'pouty';
    return 'high';
  }
  if (mode === 'energy') {
    if (v < 0.34) return 'sleepy';
    if (v < 0.68) return 'cozy';
    return 'bright';
  }
  if (v < 0.34) return 'low';
  if (v < 0.68) return 'medium';
  return 'high';
}

export function summarizeDrivesReadable(
  drives: Partial<WorkerHomeostaticDrives>,
  grudgeOverride?: number,
): string {
  const grudgeVal =
    typeof grudgeOverride === 'number' && Number.isFinite(grudgeOverride)
      ? Math.max(grudgeOverride, drives.grudge ?? 0)
      : (drives.grudge ?? 0);

  return [
    `warmth: ${bucketDriveLevel(drives.warmth, 'standard')}`,
    `loneliness: ${bucketDriveLevel(drives.loneliness, 'standard')}`,
    `curiosity: ${bucketDriveLevel(drives.curiosity, 'standard')}`,
    `playfulness: ${bucketDriveLevel(drives.playfulness, 'standard')}`,
    `energy: ${bucketDriveLevel(drives.energy, 'energy')}`,
    `trust: ${bucketDriveLevel(drives.trust, 'standard')}`,
    `grudge: ${bucketDriveLevel(grudgeVal, 'grudge')}`,
  ].join(', ');
}

export function resolveDominantMoeFacet(
  moeTraits?: Partial<Record<CortexMoeTrait, number>>,
  drives?: Partial<WorkerHomeostaticDrives>,
  grudgeOverride?: number,
): DominantMoeFacet {
  const grudge = Math.max(grudgeOverride ?? 0, drives?.grudge ?? 0);
  const shy = moeTraits?.shy ?? 0.2;
  const playful = moeTraits?.playful ?? 0.2;
  const quirky = moeTraits?.quirky ?? 0.18;
  const dreamy = moeTraits?.dreamy ?? 0.2;
  const mischievous = moeTraits?.mischievous ?? 0.15;
  const lonely = moeTraits?.lonely ?? 0.15;

  const scores: Record<DominantMoeFacet, number> = {
    cozy_gentle: (drives?.warmth ?? 0.55) * 0.65 + (drives?.trust ?? 0.55) * 0.45 + shy * 0.2,
    shy_tsundere: grudge * 1.45 + shy * 0.55 + mischievous * 0.35,
    playful_artistic:
      playful * 0.85 + quirky * 0.55 + (drives?.playfulness ?? 0.45) * 0.5 + (drives?.curiosity ?? 0.5) * 0.3,
    dreamy_reflective: dreamy * 0.9 + lonely * 0.45 + (1 - (drives?.energy ?? 0.65)) * 0.45,
  };

  let best: DominantMoeFacet = 'cozy_gentle';
  let bestVal = -Infinity;
  (Object.keys(scores) as DominantMoeFacet[]).forEach((facet) => {
    if (scores[facet] > bestVal) {
      bestVal = scores[facet];
      best = facet;
    }
  });
  return best;
}

/**
 * Pure builder producing a compact ~180–280 token Live Sensory & World Packet
 * injected cleanly into Slot 1 chat turns, reflections, and autonomous decisions.
 */
export function buildSensoryWorldPacket(
  input: SensoryWorldPacketInput,
): SensoryWorldPacketOutput {
  const nowMs = input.nowMs ?? Date.now();
  const windowMs = input.sensoryWindowMs ?? DEFAULT_SENSORY_WINDOW_MS;
  const maxChars = Math.max(360, Math.min(1120, input.maxChars ?? DEFAULT_MAX_PACKET_CHARS));

  const driveSummary = summarizeDrivesReadable(input.drives, input.grudgeScore);
  const dominantFacet = resolveDominantMoeFacet(input.moeTraits, input.drives, input.grudgeScore);

  const nearbyList = Array.from(
    new Set(
      (input.nearbyPropsWithin5m ?? [])
        .map((p) => cleanLine(p, 24))
        .filter(Boolean),
    ),
  ).slice(0, 4);

  const avatarDesc = input.avatar.present
    ? [
        'present',
        typeof input.avatar.distanceM === 'number' && Number.isFinite(input.avatar.distanceM)
          ? `${input.avatar.distanceM.toFixed(1)}m away`
          : null,
        input.avatar.posture || 'standing',
        input.avatar.recentGesture ? `recently ${cleanLine(input.avatar.recentGesture, 26)}` : null,
      ]
        .filter(Boolean)
        .join(', ')
    : 'hidden (watching from meadow camera)';

  const filteredEvents = (input.recentSensoryEvents ?? [])
    .filter((ev) => ev && nowMs - ev.ts <= windowMs && ev.description.trim().length > 0)
    .slice(-4)
    .map((ev) => cleanLine(ev.description, 52));

  const combinedMemories: string[] = [];
  const seenMem = new Set<string>();
  const pushMem = (raw: string) => {
    const cleaned = cleanLine(raw, 74);
    if (!cleaned) return;
    const key = cleaned.toLowerCase();
    if (seenMem.has(key)) return;
    seenMem.add(key);
    combinedMemories.push(cleaned);
  };

  for (const m of input.recalledMemories ?? []) {
    if (combinedMemories.length >= 4) break;
    pushMem(m);
  }
  for (const imp of input.slot2Impressions ?? []) {
    if (combinedMemories.length >= 4) break;
    pushMem(imp);
  }

  const lines: string[] = [
    '[LIVE SENSORY & WORLD PACKET]',
    `World: sky=${input.skyPhase}; activity=${cleanLine(input.miActivity || 'roaming', 30)}; nearby(<5m)=${nearbyList.length > 0 ? nearbyList.join(', ') : 'open grass'}`,
    `User Avatar: ${avatarDesc}`,
    `Drives: ${driveSummary} | facet=${dominantFacet}`,
  ];

  if (filteredEvents.length > 0) {
    lines.push(`Recent senses (<60s): ${filteredEvents.join('; ')}`);
  } else {
    lines.push('Recent senses (<60s): calm meadow breeze');
  }

  if (combinedMemories.length > 0) {
    lines.push(`Recalled memories: ${combinedMemories.map((m, i) => `(${i + 1}) ${m}`).join(' ')}`);
  }

  let text = lines.join('\n');
  if (text.length > maxChars) {
    text = `${text.slice(0, maxChars - 1).trim()}…`;
  }

  return {
    text,
    approxTokens: estimateTokenCount(text),
    recalledMemories: combinedMemories,
    recentEvents: filteredEvents,
    driveSummary,
    dominantFacet,
  };
}

// ─── Live Runtime Sensory Event Buffer & World Snapshot Registry ─────────────

const MAX_SENSORY_BUFFER = 16;
const MAX_SLOT2_IMPRESSIONS = 8;

class MiSensoryContextRegistry {
  private nextEventId = 1;
  private sensoryEvents: SensoryEventRecord[] = [];
  private slot2Impressions: Slot2ImpressionRecord[] = [];
  private worldOverride: Partial<LiveWorldContextSnapshot> | null = null;

  public recordSensoryEvent(
    kind: SensoryEventKind,
    description: string,
    nowMs = Date.now(),
  ): void {
    const clean = cleanLine(description, 72);
    if (!clean) return;
    // Deduplicate identical consecutive events within 2.5s
    const last = this.sensoryEvents[this.sensoryEvents.length - 1];
    if (last && last.kind === kind && last.description === clean && nowMs - last.ts < 2500) {
      last.ts = nowMs;
      return;
    }
    this.sensoryEvents.push({
      id: this.nextEventId++,
      kind,
      description: clean,
      ts: nowMs,
    });
    if (this.sensoryEvents.length > MAX_SENSORY_BUFFER) {
      this.sensoryEvents.splice(0, this.sensoryEvents.length - MAX_SENSORY_BUFFER);
    }
  }

  public recordSlot2Impression(
    modality: 'image' | 'audio' | 'text',
    summary: string,
    nowMs = Date.now(),
  ): void {
    const clean = cleanLine(summary, 76);
    if (!clean) return;
    const tagged = `${modality} impression: ${clean}`;
    this.slot2Impressions.push({ modality, summary: tagged, ts: nowMs });
    if (this.slot2Impressions.length > MAX_SLOT2_IMPRESSIONS) {
      this.slot2Impressions.splice(0, this.slot2Impressions.length - MAX_SLOT2_IMPRESSIONS);
    }
    this.recordSensoryEvent(modality === 'audio' ? 'audio' : 'vision', tagged, nowMs);
  }

  public updateLiveWorldSnapshot(partial: Partial<LiveWorldContextSnapshot>): void {
    this.worldOverride = {
      ...(this.worldOverride ?? {}),
      ...partial,
      updatedAt: Date.now(),
    };
  }

  public getRecentSensoryEvents(
    nowMs = Date.now(),
    windowMs = DEFAULT_SENSORY_WINDOW_MS,
  ): SensoryEventRecord[] {
    return this.sensoryEvents.filter((ev) => nowMs - ev.ts <= windowMs);
  }

  public getRecentSlot2Impressions(
    nowMs = Date.now(),
    windowMs = 15 * 60_000,
  ): string[] {
    return this.slot2Impressions
      .filter((it) => nowMs - it.ts <= windowMs)
      .slice(-3)
      .map((it) => it.summary);
  }

  public getWorldOverride(): Partial<LiveWorldContextSnapshot> | null {
    return this.worldOverride;
  }

  public clearForTests(): void {
    this.sensoryEvents = [];
    this.slot2Impressions = [];
    this.worldOverride = null;
  }
}

export const miSensoryContext = new MiSensoryContextRegistry();
