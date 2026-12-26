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
import { miPromptConfig } from './miPromptConfig';
import { clipAtWordBoundary, isLegacyMeadowMemoryText } from './miMemoryUtils';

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

export type SkyPhaseLabel = string;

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

export interface ScoredRecalledMemory {
  text: string;
  score: number;
}

export interface SensoryWorldPacketInput {
  skyPhase: SkyPhaseLabel;
  miActivity: string;
  /** Optional status of Mi's last requested action (e.g. "walking to the easel", "completed drawing at the easel"). */
  lastActionSummary?: string | null;
  nearbyPropsWithin5m: readonly string[];
  avatar: LiveAvatarWorldSnapshot;
  recalledMemories: readonly string[];
  /** Optional scored memories; entries below `minMemoryScore` are skipped so noisy low-score hits never enter prompts. */
  scoredMemories?: readonly ScoredRecalledMemory[];
  minMemoryScore?: number;
  slot2Impressions?: readonly string[];
  recentSensoryEvents: readonly SensoryEventRecord[];
  drives: Partial<WorkerHomeostaticDrives>;
  moeTraits?: Partial<Record<CortexMoeTrait, number>>;
  grudgeScore?: number;
  nowMs?: number;
  sensoryWindowMs?: number;
  maxChars?: number;
  /** Optional current user message; used to surface Sky line on demand when includeSky is false. */
  userMessage?: string;
  includeSky?: boolean;
  includeActivity?: boolean;
  includeNearbyProps?: boolean;
  includeMood?: boolean;
  includeMemories?: boolean;
  /** When true (Project Carousel world), skips Legacy Meadow memories (dew/clover/chimes/puddle). */
  excludeLegacyMeadow?: boolean;
  /** Optional compact live scene state line (e.g. falling snow, carousel spinning, carried object). */
  sceneFacts?: string | null;
  /** Optional active game state directive (20 Questions clues, live Tic-Tac-Toe, Shell Cups). */
  activeGameLine?: string | null;
  /** Optional real-time user drawing summary ("friend is sketching on the floor..."). */
  liveSketchLine?: string | null;
  /** Optional interrupted solo activity note ("winding the carousel (was about to sit...)"). */
  interruptedActivity?: string | null;
  /** Optional compact relationship/bond summary (name, tier, preferences). */
  bondSummary?: string | null;
  /** Optional one-shot return-after-absence note from miPresence. */
  returnNote?: string | null;
}

export interface SensoryWorldPacketOutput {
  text: string;
  approxTokens: number;
  recalledMemories: string[];
  recentEvents: string[];
  driveSummary: string;
  dominantFacet: DominantMoeFacet;
}

export const MIN_RECALLED_MEMORY_SCORE = 0.42;

const DEFAULT_SENSORY_WINDOW_MS = 60_000;
const DEFAULT_MAX_PACKET_CHARS = 920; // Compact ~140–220 token budget for fast NPU chat turns

function cleanLine(text: string, maxChars: number): string {
  return clipAtWordBoundary(text, maxChars);
}

/**
 * Resolves a plain-English sky & weather description strictly matching the active rendered 3D scene
 * (`skyPreset`, `timeOfDay`, and `weather` from `worldStore.ts`).
 *
 * Single source of truth rule:
 * - Whenever a scene sky preset (`paper_daylight`, `overcast`, `night`, `dream`) is active,
 *   NEVER let the real-world system clock (`circadianHour`) override bright daylight into "sunset"!
 * - Only use `circadianHour` when NO explicit scene sky preset is active (or `skyPreset === 'auto'`)
 *   and `clockMode === 'realtime'`.
 */
export function resolveSkyPhaseLabel(
  timeOfDay: TimeOfDay | string,
  weather: GardenWeather | string,
  skyPreset?: string,
  circadianHour?: number | null,
  clockMode?: 'manual' | 'realtime' | string,
): SkyPhaseLabel {
  const preset = (skyPreset ?? '').trim().toLowerCase();
  const tod = (timeOfDay ?? '').trim().toLowerCase();
  const w = (weather ?? '').trim().toLowerCase();
  const mode = (clockMode ?? 'manual').trim().toLowerCase();

  let baseSky = 'bright daylight';

  if (preset === 'night') {
    baseSky = 'starry night';
  } else if (preset === 'overcast') {
    baseSky = tod === 'twilight' || tod === 'night' ? 'overcast twilight' : 'overcast daylight';
  } else if (preset === 'dream') {
    baseSky = 'soft pastel sky';
  } else if (preset === 'paper_daylight') {
    if (tod === 'twilight' || tod === 'night') {
      baseSky = 'twilight';
    } else if (tod === 'morning' || tod === 'dawn') {
      baseSky = 'bright morning daylight';
    } else if (tod === 'sunset' || tod === 'dusk') {
      baseSky = 'golden sunset';
    } else {
      // Active rendered `paper_daylight` scene preset is ALWAYS bright daylight (never overridden by local 6pm clock!)
      baseSky = 'bright daylight';
    }
  } else if (
    mode === 'realtime' &&
    typeof circadianHour === 'number' &&
    Number.isFinite(circadianHour)
  ) {
    const h = ((circadianHour % 24) + 24) % 24;
    if (h >= 19.8 || h < 5.0) {
      baseSky = 'starry night';
    } else if (h < 7.2) {
      baseSky = 'soft dawn';
    } else if (h < 11.2) {
      baseSky = 'bright morning daylight';
    } else if (h < 14.8) {
      baseSky = 'bright daylight';
    } else if (h < 17.4) {
      baseSky = 'warm afternoon daylight';
    } else {
      baseSky = 'golden sunset';
    }
  } else if (tod === 'twilight' || tod === 'night') {
    baseSky = 'twilight';
  } else if (tod === 'morning' || tod === 'dawn') {
    baseSky = 'bright morning daylight';
  } else if (tod === 'sunset' || tod === 'dusk') {
    baseSky = 'golden sunset';
  } else {
    baseSky = 'bright daylight';
  }

  if (w === 'drizzle') {
    return `${baseSky}, light rain`;
  }
  if (w === 'petals') {
    return `${baseSky}, drifting petals`;
  }
  return baseSky;
}

/**
 * Converts Mi's internal activity state into a short, factual plain-English phrase
 * without injecting negative "NOT currently drawing" priming on idle/walking turns.
 */
export function describeMiActivityPlainEnglish(rawActivity: string): string {
  const raw = cleanLine(rawActivity || '', 48);
  const key = raw.toLowerCase();
  if (!key || key === 'roaming' || key === 'idle' || key === 'standing' || key === 'standing_idle') {
    return 'standing in the meadow';
  }
  if (key === 'walking_to_easel') return 'walking to the easel';
  if (key === 'walking_to_ground') return 'walking to a clear spot';
  if (key === 'walking_to_user') return 'walking toward the user';
  if (key === 'walking_to_bench') return 'walking to the bench';
  if (key === 'walking_to_ball') return 'walking toward the ball';
  if (key === 'walking_to_carousel') return 'walking toward the carousel';
  if (key === 'walking_to_flowers') return 'walking to water the crayon flowers';
  if (key === 'walking_to_mirror') return 'walking to the standing mirror';
  if (key === 'walking_to_mailbox') return 'walking to the mailbox';
  if (key === 'walking_to_cups') return 'walking to the three shell cups';
  if (key === 'walking_to_blocks') return 'walking to the halftone blocks';
  if (key === 'walking_to_picnic') return 'walking to the picnic blanket';
  if (key === 'walking') return 'walking across the meadow';
  if (key === 'sketching_easel' || (key.includes('easel') && (key.includes('draw') || key.includes('sketch')))) {
    return 'drawing at the easel';
  }
  if (
    key === 'sketching_ground' ||
    ((key.includes('ground') || key.includes('floor') || key.includes('meadow')) &&
      (key.includes('draw') || key.includes('sketch')))
  ) {
    return 'drawing on the ground';
  }
  if (key.includes('draw') || key.includes('sketch')) {
    return raw;
  }
  if (key === 'hugging_user') return 'hugging the user';
  if (key === 'playing_ball') return 'playing with the ball';
  if (key === 'playing_chimes') return 'listening to the wind chimes';
  if (key === 'listening_carousel') return 'watching the wooden carousel';
  if (key === 'stargazing') return 'looking through the telescope';
  if (key === 'resting_picnic') return 'resting on the picnic blanket';
  if (key === 'checking_mailbox') return 'checking the mailbox';
  if (key === 'sitting_bench') return 'sitting on the bench';
  if (key === 'resting') return 'resting quietly';
  if (key === 'with_user') return 'standing beside the user';
  return raw.replace(/_/g, ' ');
}

/**
 * Translates internal homeostatic drives into natural plain-English mood words
 * with ZERO raw internal variable names (`warmth`, `curiosity`, `drive`, `grudge`, `facet`)
 * and without biasing normal baseline turns toward affectionate/sit_together.
 */
export function summarizeDrivesReadable(
  drives: Partial<WorkerHomeostaticDrives>,
  grudgeOverride?: number,
  options?: { userActivelyChatting?: boolean },
): string {
  const grudgeVal =
    typeof grudgeOverride === 'number' && Number.isFinite(grudgeOverride)
      ? Math.max(grudgeOverride, drives.grudge ?? 0)
      : (drives.grudge ?? 0);
  const energy = typeof drives.energy === 'number' && Number.isFinite(drives.energy) ? drives.energy : 0.65;
  const aff = typeof drives.warmth === 'number' && Number.isFinite(drives.warmth) ? drives.warmth : 0.6;
  const play = typeof drives.playfulness === 'number' && Number.isFinite(drives.playfulness) ? drives.playfulness : 0.45;
  const cur = typeof drives.curiosity === 'number' && Number.isFinite(drives.curiosity) ? drives.curiosity : 0.55;
  const lonely = typeof drives.loneliness === 'number' && Number.isFinite(drives.loneliness) ? drives.loneliness : 0.2;
  const chattingNow = Boolean(options?.userActivelyChatting);

  const words: string[] = [];

  if (energy < 0.34) {
    words.push('sleepy');
  } else if (energy < 0.68) {
    words.push('relaxed');
  } else {
    words.push('awake');
  }

  if (grudgeVal >= 0.65) {
    words.push('a bit grumpy');
  } else if (grudgeVal >= 0.38) {
    words.push('slightly pouty');
  } else if (aff >= 0.85) {
    words.push('warm and close');
  } else if (cur >= 0.58) {
    words.push('curious');
  } else {
    words.push('calm');
  }

  if (!chattingNow && lonely >= 0.65) {
    words.push('missing company');
  } else if (play >= 0.52 && grudgeVal < 0.38) {
    words.push('playful');
  } else if (energy >= 0.5 && !words.includes('awake')) {
    words.push('awake');
  }

  return Array.from(new Set(words)).slice(0, 3).join(', ');
}

export function resolveDominantMoeFacet(
  moeTraits?: Partial<Record<CortexMoeTrait, number>>,
  drives?: Partial<WorkerHomeostaticDrives>,
  grudgeOverride?: number,
): DominantMoeFacet {
  const grudge = Math.max(grudgeOverride ?? 0, drives?.grudge ?? 0);
  const shy = moeTraits?.shy ?? 0.08;
  const playful = moeTraits?.playful ?? 0.08;
  const quirky = moeTraits?.quirky ?? 0.08;
  const dreamy = moeTraits?.dreamy ?? 0.08;
  const mischievous = moeTraits?.mischievous ?? 0.08;
  const lonely = moeTraits?.lonely ?? 0.08;
  const tender = moeTraits?.tender ?? 0.08;
  const proud = moeTraits?.proud ?? 0.08;
  const curious = moeTraits?.curious ?? 0.08;
  const stubborn = moeTraits?.stubborn ?? 0.08;
  const awe = moeTraits?.awe ?? 0.08;
  const serene = moeTraits?.serene ?? 0.08;

  const scores: Record<DominantMoeFacet, number> = {
    cozy_gentle:
      (drives?.warmth ?? 0.55) * 0.6 +
      (drives?.trust ?? 0.55) * 0.4 +
      tender * 0.85 +
      serene * 0.6 +
      shy * 0.15,
    shy_tsundere: grudge * 1.45 + stubborn * 0.9 + shy * 0.55 + mischievous * 0.3,
    playful_artistic:
      playful * 0.8 +
      proud * 0.55 +
      quirky * 0.5 +
      curious * 0.45 +
      awe * 0.4 +
      (drives?.playfulness ?? 0.45) * 0.45 +
      (drives?.curiosity ?? 0.5) * 0.28,
    dreamy_reflective:
      dreamy * 0.85 +
      lonely * 0.5 +
      serene * 0.35 +
      awe * 0.3 +
      (1 - (drives?.energy ?? 0.65)) * 0.42,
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

const SKY_WEATHER_TIME_QUERY_RE =
  /\b(sky|weather|cloud|clouds|rain|raining|drizzle|snow|snowing|snowflakes?|falling|winter|cold|chilly|sun|sunlight|sunset|sunrise|dawn|dusk|twilight|night|day|daylight|daytime|morning|afternoon|evening|stars|starry|moon|light|lighting|dark|bright|time|petals|wind|breeze)\b/i;

export function userMessageAsksAboutSky(userMessage?: string): boolean {
  return SKY_WEATHER_TIME_QUERY_RE.test(userMessage ?? '');
}

/**
 * Pure builder producing a concise, factual `[LIVE SCENE]` block (2–3 plain-English lines,
 * plus optional high-confidence recalled memories) with zero raw variable dumps.
 * Respects `miPromptConfig.getConfig().context` toggles (with per-call override support).
 */
export function buildSensoryWorldPacket(
  input: SensoryWorldPacketInput,
): SensoryWorldPacketOutput {
  const nowMs = input.nowMs ?? Date.now();
  const windowMs = input.sensoryWindowMs ?? DEFAULT_SENSORY_WINDOW_MS;
  const maxChars = Math.max(320, Math.min(1040, input.maxChars ?? DEFAULT_MAX_PACKET_CHARS));
  const minScore = input.minMemoryScore ?? MIN_RECALLED_MEMORY_SCORE;

  const ctxCfg = miPromptConfig.getConfig().context;
  const includeSky =
    (input.includeSky ?? ctxCfg.includeSky) || userMessageAsksAboutSky(input.userMessage);
  const includeActivity = input.includeActivity ?? ctxCfg.includeActivity;
  const includeNearbyProps = input.includeNearbyProps ?? ctxCfg.includeNearbyProps;
  const includeMood = input.includeMood ?? ctxCfg.includeMood;
  const includeMemories = input.includeMemories ?? ctxCfg.includeMemories;

  const userActivelyChatting = Boolean(input.userMessage && input.userMessage.trim().length > 0);
  const driveSummary = summarizeDrivesReadable(input.drives, input.grudgeScore, {
    userActivelyChatting,
  });
  const dominantFacet = resolveDominantMoeFacet(input.moeTraits, input.drives, input.grudgeScore);

  const nearbyList = includeNearbyProps
    ? Array.from(
        new Set(
          (input.nearbyPropsWithin5m ?? [])
            .map((p) => cleanLine(p, 24))
            .filter(Boolean),
        ),
      ).slice(0, 1)
    : [];

  const userDistPart = input.avatar.present
    ? [
        typeof input.avatar.distanceM === 'number' && Number.isFinite(input.avatar.distanceM)
          ? `your friend is ${input.avatar.distanceM.toFixed(1)}m away (${input.avatar.posture || 'standing'})`
          : `your friend is right here (${input.avatar.posture || 'standing'})`,
        input.avatar.recentGesture ? `just ${cleanLine(input.avatar.recentGesture, 24)}` : null,
      ]
        .filter(Boolean)
        .join(', ')
    : 'your friend is right here talking with you';

  const filteredEvents = (input.recentSensoryEvents ?? [])
    .filter((ev) => ev && nowMs - ev.ts <= windowMs && ev.description.trim().length > 0)
    .slice(-3)
    .map((ev) => cleanLine(ev.description, 52));

  const combinedMemories: string[] = [];
  if (includeMemories) {
    const excludeLegacyMeadow = Boolean(input.excludeLegacyMeadow);
    const seenMem = new Set<string>();
    const pushMem = (raw: string) => {
      if (excludeLegacyMeadow && isLegacyMeadowMemoryText(raw)) return;
      const cleaned = cleanLine(raw, 72);
      if (!cleaned) return;
      const key = cleaned.toLowerCase();
      if (seenMem.has(key)) return;
      seenMem.add(key);
      combinedMemories.push(cleaned);
    };

    if (input.scoredMemories && input.scoredMemories.length > 0) {
      const qualified = [...input.scoredMemories]
        .filter((m) => m && Number.isFinite(m.score) && m.score >= minScore)
        .sort((a, b) => b.score - a.score);
      for (const m of qualified) {
        if (combinedMemories.length >= 3) break;
        pushMem(m.text);
      }
    } else {
      for (const m of input.recalledMemories ?? []) {
        if (combinedMemories.length >= 3) break;
        pushMem(m);
      }
    }
    for (const imp of input.slot2Impressions ?? []) {
      if (combinedMemories.length >= 3) break;
      pushMem(imp);
    }
  }

  const rawActivityPhrase = describeMiActivityPlainEnglish(input.miActivity);
  const activityPhrase =
    input.excludeLegacyMeadow && rawActivityPhrase === 'standing in the meadow'
      ? 'standing on the white sketchbook disc'
      : rawActivityPhrase;
  const bodyDetails: string[] = [];
  if (includeActivity) {
    bodyDetails.push(`You are currently: ${activityPhrase}`);
  }
  bodyDetails.push(userDistPart);
  if (includeNearbyProps && nearbyList.length > 0) {
    bodyDetails.push(`near ${nearbyList.join(', ')}`);
  }
  if (filteredEvents.length > 0) {
    bodyDetails.push(`just happened: ${filteredEvents.join('; ')}`);
  }

  const lastActionClean = includeActivity ? cleanLine(input.lastActionSummary ?? '', 84) : '';
  const sceneFactsClean = cleanLine(input.sceneFacts ?? '', 120);
  const activeGameClean = cleanLine(input.activeGameLine ?? '', 210);
  const liveSketchClean = cleanLine(input.liveSketchLine ?? '', 130);
  const interruptedClean = cleanLine(input.interruptedActivity ?? '', 96);
  const bondClean = cleanLine(input.bondSummary ?? '', 96);
  const returnNoteClean = cleanLine(input.returnNote ?? '', 96);
  const lines: string[] = ['[LIVE SCENE]'];
  if (includeSky) {
    lines.push(`Sky: ${cleanLine(input.skyPhase || 'bright daylight', 72)}`);
  }
  if (sceneFactsClean) {
    lines.push(`Around you: ${sceneFactsClean}`);
  }
  if (returnNoteClean) {
    lines.push(`Return: ${returnNoteClean}`);
  }
  if (bodyDetails.length > 0) {
    lines.push(`${bodyDetails.join('; ')}.`);
  }
  if (interruptedClean) {
    lines.push(`Just interrupted from: ${interruptedClean}`);
  }
  if (liveSketchClean) {
    lines.push(`Live drawing: ${liveSketchClean}`);
  }
  if (activeGameClean) {
    lines.push(`Game: ${activeGameClean}`);
  }
  if (lastActionClean && !interruptedClean) {
    lines.push(`Last action: ${lastActionClean}`);
  }
  if (bondClean) {
    lines.push(`Friend: ${bondClean}`);
  }
  if (includeMood) {
    lines.push(`Mood: ${driveSummary}`);
  }

  if (includeMemories && combinedMemories.length > 0) {
    lines.push(`Remembered: ${combinedMemories.join(' | ')}`);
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
