/**
 * Two-Tier Emotional Continuity, Escalation & Anti-Jitter Hysteresis Engine (`miEmotionState.ts`)
 * -----------------------------------------------------------------------------------------------
 * Replaces the flat 2.5s reaction reset with genuine emotional inertia:
 *
 * Layer A — Acute Reaction (`reactionEmotion`, 2.0s–4.0s):
 *   Handles sharp immediate beats (startled_pinprick, eureka_aha, dramatic_gasp, cheeky_blep).
 *
 * Layer B — Lingering Emotional State (`lingeringMood`, `lingeringIntensity: 0..1`, `grudgeScore`, `recentPokeCount`):
 *   Repeated pokes, caresses, apologies, gifts, and emotional chats build real lingering momentum
 *   that decays smoothly over 25s–100s (scaled by `brain.emotionalPersistenceSec`), stepping down
 *   through natural stages (`tsundere_avert` -> `huffy_glare` -> `pouty_cheeks` -> `skeptical_squint` -> `neutral`)
 *   instead of snapping back in 2.5s — while ALWAYS decaying eventually (ZERO permanent lock-in!).
 *
 * Performance & Guardrails:
 *   - Pure mutable singleton updated inside RAF via `tick()` with ZERO per-frame heap allocations
 *   - Throttled React snapshot emissions (never triggers 60Hz setState inside RAF)
 *   - Floating hearts stay strictly event-triggered (never looped at rest or during lingering afterglow)
 */

import { useSyncExternalStore } from 'react';
import type { MiEmoteGlyphKind } from '../components/MiCharacterModel';
import type { MiExpressionPresetId, MiHandPoseId } from '../character/miExpressionRig';
import { miConfigRef } from '../config/miTuneConfig';
import {
  buildLiveSyncedMood,
  type LiveSyncedMoodSnapshot,
} from './emotionSync';
import type { MiAttitudeStance, MiEmotionId } from './miEmotions';

export type PokeEscalationTier = 1 | 2 | 3 | 4;

export type LingeringCategory =
  | 'neutral'
  | 'grudge'
  | 'warm'
  | 'shy'
  | 'playful'
  | 'wistful'
  | 'sleepy'
  | 'curious';

export interface EmotionStateSnapshot {
  activeFace: MiExpressionPresetId;
  activeLayer: 'acute' | 'lingering' | 'resting';
  lingeringMood: MiExpressionPresetId;
  lingeringCategory: LingeringCategory;
  lingeringIntensity: number; // 0..1
  grudgeScore: number; // 0..1
  recentPokeCount: number;
  warmAfterglow: number; // 0..1
  bondLevel: number; // 0..1
  sharedMomentsCount: number;
  sulkyResistPending: boolean;
  allowIdleMicroHabits: boolean;
  updatedAt: number;
}

export interface PokeStateOutcome {
  tier: PokeEscalationTier;
  recentPokeCount: number;
  grudgeScore: number;
  acutePreset: MiExpressionPresetId;
  acuteDurationMs: number;
  lingeringPreset: MiExpressionPresetId;
  handPose: MiHandPoseId;
  emoteGlyph: 'exclaim' | 'anger';
  heartsAllowed: false;
}

export interface CaressStateOutcome {
  resisted: boolean;
  reconciled: boolean;
  caressStreak: number;
  grudgeScore: number;
  acutePreset: MiExpressionPresetId;
  acuteDurationMs: number;
  lingeringPreset: MiExpressionPresetId;
  handPose: MiHandPoseId;
  heartsAllowed: boolean;
}

export interface ReconciliationOutcome {
  wasGrudging: boolean;
  previousGrudge: number;
  remainingGrudge: number;
  fullyForgiven: boolean;
  acutePreset: MiExpressionPresetId;
  lingeringPreset: MiExpressionPresetId;
  handPose: MiHandPoseId;
}

export interface EffectiveEmotionResolution {
  preset: MiExpressionPresetId;
  layer: 'acute' | 'lingering' | 'resting';
  urgent: boolean;
  handPose: MiHandPoseId | null;
  emoteGlyph: MiEmoteGlyphKind | null;
  secondaryTint: MiExpressionPresetId | null;
  secondaryWeight: number;
  allowMicroHabits: boolean;
  isSharpFlinch: boolean;
}

export type OffenseSeverity = 'mild' | 'moderate' | 'strong';

export interface ChatOffenseOutcome {
  severity: OffenseSeverity;
  previousGrudge: number;
  grudgeScore: number;
  acutePreset: MiExpressionPresetId;
  acuteDurationMs: number;
  lingeringPreset: MiExpressionPresetId;
  handPose: MiHandPoseId;
  emoteGlyph: 'anger';
  heartsAllowed: false;
}

/**
 * Detects mean, rude, scolding, or insulting language directed at Mi/Yumi.
 * Avoids false positives on negated phrases ("not dumb", "not mad") and
 * complaints about inanimate world objects ("i hate rain", "blocks are mean").
 */
export function detectUserOffenseSeverity(rawText: string): OffenseSeverity | null {
  const lower = (rawText || '').trim().toLowerCase();
  if (!lower || lower.length < 3) return null;

  // Ignore apologies or negated insults ("you're not stupid", "i don't hate you")
  if (/\b(sorry|apologize|my bad|forgive|didn'?t mean|just kidding|jk)\b/.test(lower)) {
    return null;
  }
  if (/\b(not|never|don'?t|dont|won'?t|wont|isn'?t|aren'?t|wouldn'?t)\s+(?:really\s+)?(hate|stupid|dumb|idiot|ugly|mean|rude|annoying|useless|boring|bad|worst|trash|worthless|be\s+quiet)\b/.test(lower)) {
    return null;
  }

  // Strong direct hostility
  if (
    /\b(i\s+hate\s+you|hate\s+you|shut\s*(?:the\s+\w+\s+)?up|go\s+away|leave\s+me\s+alone|you(?:'re|\s+are)\s+(?:worthless|trash|garbage|awful|terrible|horrible|pathetic|disgusting|the\s+worst|so\s+ugly|ugly)|nobody\s+likes\s+you|i\s+don'?t\s+like\s+you|dont\s+like\s+you|fuck\s+you|f\s*you)\b/.test(
      lower,
    )
  ) {
    return 'strong';
  }

  // Moderate direct insults / scolding
  if (
    /\b(you(?:'re|\s+are)\s+(?:so\s+|really\s+|super\s+|kind\s+of\s+)?(?:dumb|stupid|an?\s+idiot|idiot|moron|annoying|rude|mean|boring|useless|lame|cringe|slow|silly|brat|bad|broken|fake)|stupid\s+(?:mi|yumi|ai|bot|girl)|dumb\s+(?:mi|yumi|ai|bot|girl)|bad\s+(?:mi|yumi)|you\s+suck|shut\s+it|stop\s+talking|don'?t\s+talk\s+to\s+me|you\s+annoy\s+me|ur\s+(?:dumb|stupid|annoying|ugly|mean|rude))\b/.test(
      lower,
    ) ||
    /(?:^|[,.!?]\s*|\bplease\s+|\bjust\s+)be\s+quiet\b/.test(lower)
  ) {
    return 'moderate';
  }

  // Mild standalone insults or snappy rude remarks (only when not clearly about an object like "blocks/rain/mirror/game")
  const mentionsWorldObject = /\b(blocks?|rain|snow|mirror|cups?|game|weather|world|ground|floor|ball|carousel|easel|lantern|music|song|drawing)\b/.test(
    lower,
  );
  if (
    !mentionsWorldObject &&
    /\b(stupid|idiot|moron|dumb|ugly|useless|worthless|annoying|rude|meanie|jerk|loser|trash|sucks|boring)\b/.test(
      lower,
    )
  ) {
    return 'mild';
  }

  return null;
}

export type WarmthKind =
  | 'compliment'
  | 'praise_work'
  | 'love_affection'
  | 'miss_you'
  | 'comfort';

export interface WarmMomentOutcome {
  kind: WarmthKind;
  bondLevel: number;
  sharedMomentsCount: number;
  acutePreset: MiExpressionPresetId;
  lingeringPreset: MiExpressionPresetId;
  handPose: MiHandPoseId;
  emoteGlyph: MiEmoteGlyphKind;
  heartsAllowed: boolean;
}

/**
 * Detects genuine compliments, praise, affection, reunion warmth, or comfort directed at Mi/Yumi.
 * Strictly ignores insults, negations, and hostile messages.
 */
export function detectUserWarmthKind(rawText: string): WarmthKind | null {
  const lower = (rawText || '').trim().toLowerCase();
  if (!lower || lower.length < 3) return null;
  if (detectUserOffenseSeverity(lower) !== null) return null;
  if (/\b(not|never|don'?t|dont|isn'?t|aren'?t)\s+(?:really\s+)?(cute|pretty|adorable|sweet|smart|love|miss|like|good|amazing|best|wonderful)\b/.test(lower)) {
    return null;
  }

  if (/\b(i\s+love\s+you|love\s+you|you(?:'re|\s+are)\s+my\s+favorite|you(?:'re|\s+are)\s+the\s+best|adore\s+you|love\s+hanging\s+out\s+with\s+you|glad\s+you\s+exist)\b/.test(lower)) {
    return 'love_affection';
  }
  if (/\b(i\s+missed\s+you|missed\s+you|miss\s+you|glad\s+to\s+see\s+you|happy\s+to\s+see\s+you|good\s+to\s+see\s+you)\b/.test(lower)) {
    return 'miss_you';
  }
  if (/\b(it(?:'s|\s+is)\s+okay|don'?t\s+be\s+sad|dont\s+be\s+sad|you(?:'re|\s+are)\s+not\s+alone|i(?:'m|\s+am)\s+right\s+here|i\s+won'?t\s+leave|here\s+with\s+you|staying\s+with\s+you)\b/.test(lower)) {
    return 'comfort';
  }
  if (/\b(good\s+job|well\s+done|nice\s+(?:drawing|sketch|work|job|catch|kick)|you(?:'re|\s+are)\s+(?:so\s+)?(?:smart|clever|talented|brilliant|amazing|awesome|great)|proud\s+of\s+you|impressive)\b/.test(lower)) {
    return 'praise_work';
  }
  if (/\b(you(?:'re|\s+are)\s+(?:so\s+|really\s+|super\s+|very\s+)?(?:cute|adorable|pretty|sweet|lovely|charming|kind|gentle|precious|cool)|cute\s+(?:mi|yumi|cloak|hat|bow|eyes|smile)|i\s+like\s+your\s+(?:eyes|cloak|hair|bow|hat|voice|smile))\b/.test(lower)) {
    return 'compliment';
  }

  return null;
}

const BOND_STORAGE_KEY = 'mi_emotional_bond_v1';
const POKE_WINDOW_MS = 20_000;
const BASE_PERSISTENCE_SEC = 65;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function isSharpFlinchPreset(id: MiExpressionPresetId | null): boolean {
  return id === 'startled_pinprick' || id === 'dramatic_gasp';
}

export class MiEmotionStateEngine {
  // Layer A — Acute reaction
  private acutePreset: MiExpressionPresetId | null = null;
  private acuteExpiresAt = 0;
  private acuteHandPose: MiHandPoseId | null = null;
  private acuteEmoteGlyph: MiEmoteGlyphKind | null = null;
  private acuteUrgent = false;

  // Layer B — Lingering emotional state
  private lingeringMood: MiExpressionPresetId = 'neutral';
  private lingeringCategory: LingeringCategory = 'neutral';
  private lingeringIntensity = 0;
  private lingeringBaseHoldSec = 35;

  // Grudge & touch memory
  private grudgeScore = 0;
  private grudgePeak = 0;
  private grudgeBaseHoldSec = 65;
  private pokeTimestamps: number[] = [];
  private recentPokeCount = 0;
  private lastPokeAtMs = 0;
  private sulkyResistConsumed = false;

  // Positive / warm continuity & emotional bond
  private caressStreak = 0;
  private lastCaressAtMs = 0;
  private warmAfterglow = 0;
  private bondLevel = 0.26;
  private sharedMomentsCount = 0;
  private warmthStreak = 0;
  private lastUserPresenceAtMs = 0;
  private bondLoaded = false;

  // Anti-jitter dwell hysteresis (non-urgent transitions require >= minDwellSec)
  private displayedPreset: MiExpressionPresetId = 'neutral';
  private displayedLayer: 'acute' | 'lingering' | 'resting' = 'resting';
  private displayedSinceMs = 0;
  private pendingPreset: MiExpressionPresetId | null = null;
  private pendingSinceMs = 0;

  // Snapshot / subscriber throttling (zero 60Hz setState!)
  private listeners = new Set<() => void>();
  private liveMoodListeners = new Set<() => void>();
  private lastEmitMs = 0;
  private lastLiveMoodEmitMs = 0;
  private liveSyncedMood: LiveSyncedMoodSnapshot = {
    facePreset: 'neutral',
    dominant: 'curious',
    secondary: 'cozy',
    secondaryWeight: 0.16,
    legacyMood: 'curious',
    compoundLabel: 'calmly attentive',
    layer: 'calm',
    intensity: 0.32,
    color: '#313466',
    attitude: 'quiet_observant',
    updatedAt: 0,
  };
  private snapshot: EmotionStateSnapshot = {
    activeFace: 'neutral',
    activeLayer: 'resting',
    lingeringMood: 'neutral',
    lingeringCategory: 'neutral',
    lingeringIntensity: 0,
    grudgeScore: 0,
    recentPokeCount: 0,
    warmAfterglow: 0,
    bondLevel: 0.26,
    sharedMomentsCount: 0,
    sulkyResistPending: false,
    allowIdleMicroHabits: true,
    updatedAt: 0,
  };

  private ensureBondLoaded(): void {
    if (this.bondLoaded) return;
    this.bondLoaded = true;
    if (typeof window === 'undefined' || !window.localStorage) return;
    try {
      const raw = window.localStorage.getItem(BOND_STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw) as { bondLevel?: number; sharedMomentsCount?: number };
      if (typeof parsed.bondLevel === 'number' && Number.isFinite(parsed.bondLevel)) {
        this.bondLevel = clamp(parsed.bondLevel, 0.1, 1.0);
      }
      if (typeof parsed.sharedMomentsCount === 'number' && Number.isFinite(parsed.sharedMomentsCount)) {
        this.sharedMomentsCount = Math.max(0, Math.round(parsed.sharedMomentsCount));
      }
    } catch {
      /* ignore storage errors */
    }
  }

  private persistBond(): void {
    if (typeof window === 'undefined' || !window.localStorage) return;
    try {
      window.localStorage.setItem(
        BOND_STORAGE_KEY,
        JSON.stringify({
          bondLevel: Math.round(this.bondLevel * 1000) / 1000,
          sharedMomentsCount: this.sharedMomentsCount,
        }),
      );
    } catch {
      /* ignore storage errors */
    }
  }

  public getBondLevel(): number {
    this.ensureBondLoaded();
    return this.bondLevel;
  }

  public getSharedMomentsCount(): number {
    this.ensureBondLoaded();
    return this.sharedMomentsCount;
  }

  public getBondLabel(): string {
    const b = this.getBondLevel();
    if (b >= 0.82) return 'deeply trusting & close';
    if (b >= 0.62) return 'warm & comfortable';
    if (b >= 0.42) return 'friendly & familiar';
    return 'quietly getting to know you';
  }

  public recordSharedMoment(
    kind: 'carousel' | 'sketch' | 'ball' | 'cups' | 'mail' | 'hug' | 'caress' | 'chat_warm',
    nowMs = Date.now(),
  ): number {
    this.ensureBondLoaded();
    const bump =
      kind === 'hug'
        ? 0.055
        : kind === 'carousel' || kind === 'sketch' || kind === 'mail'
          ? 0.038
          : kind === 'caress' || kind === 'chat_warm'
            ? 0.032
            : 0.025;
    this.bondLevel = clamp(this.bondLevel + bump, 0.1, 1.0);
    this.sharedMomentsCount += 1;
    this.lastUserPresenceAtMs = nowMs;
    this.persistBond();
    this.emit(nowMs, false);
    return this.bondLevel;
  }

  public checkReturnAfterAbsence(nowMs = Date.now()): { returnedAfterLongPause: boolean; absentSec: number } {
    const prev = this.lastUserPresenceAtMs;
    this.lastUserPresenceAtMs = nowMs;
    if (prev <= 0) return { returnedAfterLongPause: false, absentSec: 0 };
    const absentSec = (nowMs - prev) / 1000;
    return { returnedAfterLongPause: absentSec >= 45, absentSec };
  }

  public recordWarmMoment(kind: WarmthKind, nowMs = Date.now()): WarmMomentOutcome {
    this.ensureBondLoaded();
    this.warmthStreak += 1;
    this.lastUserPresenceAtMs = nowMs;
    const heartsAllowed = this.grudgeScore < 0.35;

    if (this.grudgeScore > 0) {
      this.grudgeScore = clamp(this.grudgeScore - (kind === 'comfort' || kind === 'love_affection' ? 0.2 : 0.12), 0, 1);
      if (this.grudgeScore < 0.06) this.grudgeScore = 0;
    }

    const bondDelta =
      kind === 'love_affection' || kind === 'comfort'
        ? 0.05
        : kind === 'miss_you' || kind === 'praise_work'
          ? 0.038
          : 0.03;
    this.bondLevel = clamp(this.bondLevel + bondDelta, 0.1, 1.0);
    this.sharedMomentsCount += 1;
    this.warmAfterglow = clamp(this.warmAfterglow + 0.34, 0.32, 0.92);
    this.persistBond();

    let acutePreset: MiExpressionPresetId = 'flustered_blush';
    let lingeringPreset: MiExpressionPresetId = 'soft_content';
    let lingeringCat: LingeringCategory = 'warm';
    let handPose: MiHandPoseId = 'hands_shy_fidget';
    let emoteGlyph: MiEmoteGlyphKind = heartsAllowed ? 'heart' : 'none';

    if (kind === 'praise_work') {
      acutePreset = 'proud_puff';
      lingeringPreset = 'gentle_smile';
      lingeringCat = 'playful';
      handPose = 'hands_hips_pout';
      emoteGlyph = 'sparkle';
    } else if (kind === 'love_affection') {
      acutePreset = this.bondLevel >= 0.55 ? 'adore_brief' : 'flustered_blush';
      lingeringPreset = 'cozy_warm';
      lingeringCat = 'warm';
      handPose = this.bondLevel >= 0.55 ? 'hands_wistful_clutch' : 'hands_embarrassed_peek';
      emoteGlyph = heartsAllowed ? 'heart' : 'none';
    } else if (kind === 'miss_you' || kind === 'comfort') {
      acutePreset = 'touched_teary';
      lingeringPreset = 'cozy_warm';
      lingeringCat = 'warm';
      handPose = 'hands_wistful_clutch';
      emoteGlyph = heartsAllowed ? 'heart' : 'sparkle';
    } else {
      acutePreset = this.warmthStreak % 2 === 1 ? 'flustered_blush' : 'embarrassed_hide';
      lingeringPreset = 'shy_avert';
      lingeringCat = 'shy';
      handPose = 'hands_embarrassed_peek';
      emoteGlyph = heartsAllowed ? 'heart' : 'none';
    }

    if (this.grudgeScore < 0.35) {
      this.lingeringCategory = lingeringCat;
      this.lingeringMood = lingeringPreset;
      this.lingeringIntensity = Math.max(this.lingeringIntensity, 0.62);
      this.lingeringBaseHoldSec = 42;
      this.setAcuteReaction(acutePreset, 3600, handPose, emoteGlyph, nowMs, true);
    }
    this.emit(nowMs, true);

    return {
      kind,
      bondLevel: this.bondLevel,
      sharedMomentsCount: this.sharedMomentsCount,
      acutePreset,
      lingeringPreset,
      handPose,
      emoteGlyph,
      heartsAllowed,
    };
  }

  private getPersistenceScale(): number {
    const sec = miConfigRef.current?.brain?.emotionalPersistenceSec ?? BASE_PERSISTENCE_SEC;
    return clamp(sec, 15, 180) / BASE_PERSISTENCE_SEC;
  }

  public getMinDwellSec(): number {
    const dwell = miConfigRef.current?.brain?.minDwellHysteresisSec ?? 2.4;
    return clamp(dwell, 1.0, 5.0);
  }

  public getTransitionSmoothing(): number {
    const sm = miConfigRef.current?.brain?.emotionTransitionSmoothing ?? 0.55;
    return clamp(sm, 0.0, 1.0);
  }

  public subscribe(cb: () => void): () => void {
    this.listeners.add(cb);
    return () => {
      this.listeners.delete(cb);
    };
  }

  public getSnapshot(): EmotionStateSnapshot {
    return this.snapshot;
  }

  public subscribeLiveMood(cb: () => void): () => void {
    this.liveMoodListeners.add(cb);
    return () => {
      this.liveMoodListeners.delete(cb);
    };
  }

  public getLiveSyncedMood(): LiveSyncedMoodSnapshot {
    return this.liveSyncedMood;
  }

  /**
   * Publishes the single-source-of-truth live synced emotion computed in ChibiCharacter
   * (exact 3D face preset + blended 18-emotion pair + intensity + layer).
   * Throttled so React UI updates smoothly (~4Hz or immediately on label/layer change)
   * with zero wasted allocations inside useFrame.
   */
  public publishLiveSyncedMood(params: {
    facePreset: string;
    brainDominant: MiEmotionId;
    brainSecondary: MiEmotionId;
    attitude: MiAttitudeStance;
    rawLayer: 'acute' | 'lingering' | 'resting';
    arousal: number;
    valence: number;
    nowMs: number;
  }): LiveSyncedMoodSnapshot {
    const prev = this.liveSyncedMood;
    const mappedLayer: 'spike' | 'lingering' | 'calm' =
      params.rawLayer === 'acute'
        ? 'spike'
        : params.rawLayer === 'lingering'
          ? 'lingering'
          : 'calm';
    const presetClean = params.facePreset || 'neutral';
    const elapsed = params.nowMs - this.lastLiveMoodEmitMs;
    const sameFaceAndLayer =
      prev.facePreset === presetClean &&
      prev.layer === mappedLayer &&
      prev.attitude === params.attitude &&
      (presetClean !== 'neutral' || prev.dominant === params.brainDominant);

    if (sameFaceAndLayer && elapsed < 280) {
      return prev;
    }

    // Prevent calm-to-calm HUD flicker within 1.2s while keeping spikes & exits instantaneous
    if (
      prev.updatedAt > 0 &&
      prev.layer === 'calm' &&
      mappedLayer === 'calm' &&
      elapsed < 1200
    ) {
      return prev;
    }

    const next = buildLiveSyncedMood({
      facePreset: presetClean,
      brainDominant: params.brainDominant,
      brainSecondary: params.brainSecondary,
      attitude: params.attitude,
      rawLayer: params.rawLayer,
      lingeringIntensity: this.lingeringIntensity,
      grudgeScore: this.grudgeScore,
      arousal: params.arousal,
      valence: params.valence,
      nowMs: params.nowMs,
    });

    const changed =
      prev.facePreset !== next.facePreset ||
      prev.dominant !== next.dominant ||
      prev.secondary !== next.secondary ||
      prev.compoundLabel !== next.compoundLabel ||
      prev.layer !== next.layer ||
      prev.attitude !== next.attitude ||
      Math.abs(prev.intensity - next.intensity) >= 0.03;

    if (!changed) {
      return prev;
    }

    this.lastLiveMoodEmitMs = params.nowMs;
    this.liveSyncedMood = next;
    this.liveMoodListeners.forEach((cb) => cb());
    return next;
  }

  private emit(nowMs: number, force = false): void {
    if (!force && nowMs - this.lastEmitMs < 260) return;
    const nextAllow = this.allowIdleMicroHabits();
    const roundedLingering = Math.round(this.lingeringIntensity * 100) / 100;
    const roundedGrudge = Math.round(this.grudgeScore * 100) / 100;
    const roundedWarm = Math.round(this.warmAfterglow * 100) / 100;
    const roundedBond = Math.round(this.bondLevel * 100) / 100;
    const nextResistPending = this.grudgeScore > 0.6 && !this.sulkyResistConsumed;

    if (
      !force &&
      this.snapshot.activeFace === this.displayedPreset &&
      this.snapshot.activeLayer === this.displayedLayer &&
      this.snapshot.lingeringMood === this.lingeringMood &&
      this.snapshot.lingeringCategory === this.lingeringCategory &&
      this.snapshot.lingeringIntensity === roundedLingering &&
      this.snapshot.grudgeScore === roundedGrudge &&
      this.snapshot.recentPokeCount === this.recentPokeCount &&
      this.snapshot.warmAfterglow === roundedWarm &&
      this.snapshot.bondLevel === roundedBond &&
      this.snapshot.sharedMomentsCount === this.sharedMomentsCount &&
      this.snapshot.sulkyResistPending === nextResistPending &&
      this.snapshot.allowIdleMicroHabits === nextAllow
    ) {
      return;
    }

    this.lastEmitMs = nowMs;
    this.snapshot = {
      activeFace: this.displayedPreset,
      activeLayer: this.displayedLayer,
      lingeringMood: this.lingeringMood,
      lingeringCategory: this.lingeringCategory,
      lingeringIntensity: roundedLingering,
      grudgeScore: roundedGrudge,
      recentPokeCount: this.recentPokeCount,
      warmAfterglow: roundedWarm,
      bondLevel: roundedBond,
      sharedMomentsCount: this.sharedMomentsCount,
      sulkyResistPending: nextResistPending,
      allowIdleMicroHabits: nextAllow,
      updatedAt: nowMs,
    };
    this.listeners.forEach((cb) => cb());
  }

  public reset(nowMs = Date.now()): void {
    this.acutePreset = null;
    this.acuteExpiresAt = 0;
    this.acuteHandPose = null;
    this.acuteEmoteGlyph = null;
    this.acuteUrgent = false;
    this.lingeringMood = 'neutral';
    this.lingeringCategory = 'neutral';
    this.lingeringIntensity = 0;
    this.lingeringBaseHoldSec = 35;
    this.grudgeScore = 0;
    this.grudgePeak = 0;
    this.grudgeBaseHoldSec = 65;
    this.pokeTimestamps.length = 0;
    this.recentPokeCount = 0;
    this.lastPokeAtMs = 0;
    this.sulkyResistConsumed = false;
    this.caressStreak = 0;
    this.lastCaressAtMs = 0;
    this.warmAfterglow = 0;
    this.bondLevel = 0.26;
    this.sharedMomentsCount = 0;
    this.warmthStreak = 0;
    this.lastUserPresenceAtMs = 0;
    this.displayedPreset = 'neutral';
    this.displayedLayer = 'resting';
    this.displayedSinceMs = nowMs;
    this.pendingPreset = null;
    this.pendingSinceMs = 0;
    this.emit(nowMs, true);
  }

  /**
   * Idle micro-habits (random daydream, head-tilt, cheerful glance) MUST ONLY fire
   * when lingeringIntensity < 0.25 and grudgeScore < 0.2 so Mi never looks cheerful
   * or distracted while actively sulking or flustered.
   */
  public allowIdleMicroHabits(): boolean {
    return this.lingeringIntensity < 0.25 && this.grudgeScore < 0.2;
  }

  public getGrudgeScore(): number {
    return this.grudgeScore;
  }

  /**
   * Gently softens active grudge (used when Mi exercises a boundary refusal or receives warmth)
   * without touching the poke/caress state machine.
   */
  public softenGrudge(amount: number, nowMs = Date.now()): number {
    if (this.grudgeScore <= 0 || amount <= 0) return this.grudgeScore;
    this.grudgeScore = clamp(this.grudgeScore - amount, 0, 1);
    if (this.grudgeScore < 0.04) {
      this.grudgeScore = 0;
    }
    if (this.lingeringCategory === 'grudge') {
      this.lingeringIntensity = clamp(this.grudgeScore, 0, 1);
    }
    this.emit(nowMs, true);
    return this.grudgeScore;
  }

  public getRecentPokeCount(): number {
    return this.recentPokeCount;
  }

  public getLingeringMood(): MiExpressionPresetId {
    return this.lingeringMood;
  }

  public getLingeringIntensity(): number {
    return this.lingeringIntensity;
  }

  public getActiveFace(): MiExpressionPresetId {
    return this.displayedPreset;
  }

  /**
   * Maps current grudgeScore into a gradual staged sulk expression so a deep grudge
   * steps down organically (`tsundere_avert` -> `huffy_glare` -> `pouty_cheeks` -> `skeptical_squint` -> `neutral`)
   * instead of snapping straight from furious to neutral.
   */
  public resolveGrudgeStagePreset(grudge = this.grudgeScore, pokeCount = this.recentPokeCount): MiExpressionPresetId {
    if (grudge >= 0.78) {
      return pokeCount >= 11 ? 'gloomy_shadow' : 'tsundere_avert';
    }
    if (grudge >= 0.52) {
      return 'huffy_glare';
    }
    if (grudge >= 0.26) {
      return 'pouty_cheeks';
    }
    if (grudge >= 0.12) {
      return 'skeptical_squint';
    }
    return 'neutral';
  }

  public resolveGrudgeHandPose(grudge = this.grudgeScore): MiHandPoseId {
    if (grudge >= 0.78) return 'hands_tsundere_turn';
    if (grudge >= 0.45) return 'hands_hips_pout';
    return 'hands_rest';
  }

  /**
   * Multi-stage poke escalation & grudge accumulation:
   * - Tier 1 (1 poke): brief startled_pinprick (2.2s), grudge = 0
   * - Tier 2 (2–4 pokes within 20s): pouty_cheeks (4.0s) -> lingers 18–30s
   * - Tier 3 (5–8 pokes): huffy_glare (hands_hips_pout) -> lingers 40–60s
   * - Tier 4 (9+ pokes): tsundere_avert / gloomy_shadow -> lingers 65–100s (staged decay)
   */
  public recordPoke(nowMs = Date.now()): PokeStateOutcome {
    const pScale = this.getPersistenceScale();

    // Prune pokes older than 20s unless an active grudge keeps the counting streak alive
    const windowCutoff = nowMs - POKE_WINDOW_MS;
    while (this.pokeTimestamps.length > 0 && this.pokeTimestamps[0] < windowCutoff) {
      this.pokeTimestamps.shift();
    }
    this.pokeTimestamps.push(nowMs);

    // If grudge is still active from recent pokes, keep incrementing cumulative count; otherwise use 20s window count
    if (this.grudgeScore >= 0.14 && nowMs - this.lastPokeAtMs < Math.max(35_000, 55_000 * pScale)) {
      this.recentPokeCount = Math.max(this.recentPokeCount + 1, this.pokeTimestamps.length);
    } else {
      this.recentPokeCount = this.pokeTimestamps.length;
    }
    this.lastPokeAtMs = nowMs;
    this.warmAfterglow = Math.max(0, this.warmAfterglow - 0.35);
    this.caressStreak = 0;

    let tier: PokeEscalationTier = 1;
    let acutePreset: MiExpressionPresetId = 'startled_pinprick';
    let acuteDurationMs = 2200;
    let lingeringPreset: MiExpressionPresetId = 'neutral';
    let handPose: MiHandPoseId = 'hands_startled_flinch';
    let emoteGlyph: 'exclaim' | 'anger' = 'exclaim';

    if (this.recentPokeCount <= 1 && this.grudgeScore < 0.2) {
      // Tier 1: single poke — brief startle, settles calmly back to resting
      tier = 1;
      acutePreset = 'startled_pinprick';
      acuteDurationMs = 2200;
      lingeringPreset = 'neutral';
      handPose = 'hands_startled_flinch';
      emoteGlyph = 'exclaim';
      this.grudgeScore = 0;
      this.lingeringCategory = 'neutral';
      this.lingeringMood = 'neutral';
      this.lingeringIntensity = 0;
      this.sulkyResistConsumed = false;
    } else if (this.recentPokeCount <= 4) {
      // Tier 2 (2–4 pokes): pouty_cheeks (4s) -> lingers 18–30s
      tier = 2;
      acutePreset = 'pouty_cheeks';
      acuteDurationMs = 4000;
      handPose = 'hands_hips_pout';
      emoteGlyph = 'anger';
      const targetGrudge = clamp(0.28 + (this.recentPokeCount - 2) * 0.1, 0.28, 0.48);
      this.grudgeScore = Math.max(this.grudgeScore, targetGrudge);
      this.grudgePeak = this.grudgeScore;
      const baseHoldSec = 18 + (this.recentPokeCount - 2) * 6; // 18s..30s at 1x
      this.grudgeBaseHoldSec = baseHoldSec;
      lingeringPreset = this.resolveGrudgeStagePreset();
      this.lingeringCategory = 'grudge';
      this.lingeringMood = lingeringPreset;
      this.lingeringIntensity = clamp(this.grudgeScore * 1.15, 0.35, 0.7);
      this.lingeringBaseHoldSec = baseHoldSec;
      this.sulkyResistConsumed = false;
    } else if (this.recentPokeCount <= 8) {
      // Tier 3 (5–8 pokes): huffy_glare -> lingers 40–60s
      tier = 3;
      acutePreset = 'huffy_glare';
      acuteDurationMs = 4000;
      handPose = 'hands_hips_pout';
      emoteGlyph = 'anger';
      const targetGrudge = clamp(0.56 + (this.recentPokeCount - 5) * 0.075, 0.56, 0.78);
      this.grudgeScore = Math.max(this.grudgeScore, targetGrudge);
      this.grudgePeak = this.grudgeScore;
      const baseHoldSec = 40 + (this.recentPokeCount - 5) * 6.5; // 40s..60s at 1x
      this.grudgeBaseHoldSec = baseHoldSec;
      lingeringPreset = this.resolveGrudgeStagePreset();
      this.lingeringCategory = 'grudge';
      this.lingeringMood = lingeringPreset;
      this.lingeringIntensity = clamp(this.grudgeScore * 1.1, 0.62, 0.88);
      this.lingeringBaseHoldSec = baseHoldSec;
      this.sulkyResistConsumed = false;
    } else {
      // Tier 4 (9+ pokes): full sulk/grudge (tsundere_avert / gloomy_shadow) -> lingers 65–100s
      tier = 4;
      acutePreset = this.recentPokeCount >= 11 && this.recentPokeCount % 2 === 1 ? 'gloomy_shadow' : 'tsundere_avert';
      acuteDurationMs = 4000;
      handPose = 'hands_tsundere_turn';
      emoteGlyph = 'anger';
      const targetGrudge = clamp(0.84 + (this.recentPokeCount - 9) * 0.04, 0.84, 1.0);
      this.grudgeScore = Math.max(this.grudgeScore, targetGrudge);
      this.grudgePeak = this.grudgeScore;
      const baseHoldSec = clamp(65 + (this.recentPokeCount - 9) * 9, 65, 100); // 65s..100s at 1x
      this.grudgeBaseHoldSec = baseHoldSec;
      lingeringPreset = this.resolveGrudgeStagePreset();
      this.lingeringCategory = 'grudge';
      this.lingeringMood = lingeringPreset;
      this.lingeringIntensity = clamp(0.86 + (this.grudgeScore - 0.8) * 0.7, 0.85, 1.0);
      this.lingeringBaseHoldSec = baseHoldSec;
      this.sulkyResistConsumed = false;
    }

    this.setAcuteReaction(acutePreset, acuteDurationMs, handPose, emoteGlyph, nowMs, true);
    this.emit(nowMs, true);

    return {
      tier,
      recentPokeCount: this.recentPokeCount,
      grudgeScore: this.grudgeScore,
      acutePreset,
      acuteDurationMs,
      lingeringPreset,
      handPose,
      emoteGlyph,
      heartsAllowed: false,
    };
  }

  /**
   * Escalates grudge from rude/mean/insulting chat messages (stackable up to 1.0!).
   * Ensures words matter just as much as physical pokes, with natural staged decay.
   */
  public recordChatOffense(
    severity: OffenseSeverity = 'moderate',
    nowMs = Date.now(),
  ): ChatOffenseOutcome {
    const previousGrudge = this.grudgeScore;
    const delta = severity === 'strong' ? 0.52 : severity === 'moderate' ? 0.38 : 0.26;
    const floor = severity === 'strong' ? 0.52 : severity === 'moderate' ? 0.38 : 0.26;

    this.grudgeScore = clamp(Math.max(this.grudgeScore + delta, floor), 0, 1);
    this.grudgePeak = Math.max(this.grudgePeak, this.grudgeScore);
    this.grudgeBaseHoldSec = clamp(32 + this.grudgeScore * 58, 32, 95);
    this.warmAfterglow = Math.max(0, this.warmAfterglow - 0.35);
    this.caressStreak = 0;
    this.sulkyResistConsumed = false;

    const acutePreset: MiExpressionPresetId =
      this.grudgeScore >= 0.78
        ? severity === 'strong'
          ? 'gloomy_shadow'
          : 'tsundere_avert'
        : this.grudgeScore >= 0.48
          ? 'huffy_glare'
          : 'pouty_cheeks';
    const handPose: MiHandPoseId =
      this.grudgeScore >= 0.78 ? 'hands_tsundere_turn' : 'hands_hips_pout';
    const lingeringPreset = this.resolveGrudgeStagePreset();

    this.lingeringCategory = 'grudge';
    this.lingeringMood = lingeringPreset;
    this.lingeringIntensity = clamp(this.grudgeScore * 1.1, 0.35, 1.0);
    this.lingeringBaseHoldSec = this.grudgeBaseHoldSec;

    this.setAcuteReaction(acutePreset, 4000, handPose, 'anger', nowMs, true);
    this.emit(nowMs, true);

    return {
      severity,
      previousGrudge,
      grudgeScore: this.grudgeScore,
      acutePreset,
      acuteDurationMs: 4000,
      lingeringPreset,
      handPose,
      emoteGlyph: 'anger',
      heartsAllowed: false,
    };
  }

  /**
   * Gentle caress handling:
   * - If grudgeScore > 0.6 on the FIRST caress: brief tsundere resistance (`tsundere_avert`, no hearts yet)
   *   that chips away at grudge (`-0.24`).
   * - Second caress (or grudge <= 0.6): visibly softens her (`shy_avert` -> `soft_content`) and melts grudge!
   * - Calm positive caresses build a 25s–50s calm afterglow (`soft_content` / `gentle_smile` / `shy_avert`),
   *   ZERO looping hearts!
   */
  public recordCaress(
    nowMs = Date.now(),
    emotionHint?: 'shy' | 'sleepy' | null,
  ): CaressStateOutcome {
    if (nowMs - this.lastCaressAtMs > 24_000) {
      this.caressStreak = 0;
    }
    this.lastCaressAtMs = nowMs;
    this.caressStreak += 1;

    // High-grudge first caress meets brief tsundere resistance!
    if (this.grudgeScore > 0.6 && !this.sulkyResistConsumed) {
      this.sulkyResistConsumed = true;
      this.grudgeScore = clamp(this.grudgeScore - 0.24, 0.36, 1.0);
      this.lingeringCategory = 'grudge';
      this.lingeringMood = 'tsundere_avert';
      this.lingeringIntensity = clamp(this.grudgeScore, 0.42, 0.8);
      this.setAcuteReaction('tsundere_avert', 2800, 'hands_tsundere_turn', 'none', nowMs, true);
      this.emit(nowMs, true);
      return {
        resisted: true,
        reconciled: false,
        caressStreak: this.caressStreak,
        grudgeScore: this.grudgeScore,
        acutePreset: 'tsundere_avert',
        acuteDurationMs: 2800,
        lingeringPreset: 'tsundere_avert',
        handPose: 'hands_tsundere_turn',
        heartsAllowed: false,
      };
    }

    // Second caress (or moderate grudge) actively melts grudge and reconciles!
    if (this.grudgeScore >= 0.14) {
      this.grudgeScore = clamp(this.grudgeScore - 0.48, 0, 1.0);
      const cleared = this.grudgeScore < 0.14;
      if (cleared) {
        this.grudgeScore = 0;
        this.recentPokeCount = 0;
        this.pokeTimestamps.length = 0;
        this.sulkyResistConsumed = false;
      }
      const acutePreset: MiExpressionPresetId = cleared ? 'shy_avert' : 'soft_content';
      const lingeringPreset: MiExpressionPresetId = cleared ? 'soft_content' : 'shy_avert';
      this.lingeringCategory = cleared ? 'warm' : 'shy';
      this.lingeringMood = lingeringPreset;
      this.lingeringIntensity = 0.56;
      this.lingeringBaseHoldSec = 32;
      this.warmAfterglow = clamp(this.warmAfterglow + 0.36, 0, 0.85);
      this.setAcuteReaction(acutePreset, 2600, 'hands_shy_fidget', 'heart', nowMs, true);
      this.emit(nowMs, true);
      return {
        resisted: false,
        reconciled: true,
        caressStreak: this.caressStreak,
        grudgeScore: this.grudgeScore,
        acutePreset,
        acuteDurationMs: 2600,
        lingeringPreset,
        handPose: 'hands_shy_fidget',
        heartsAllowed: true,
      };
    }

    // Normal affectionate caress progression -> calm 25s–50s afterglow (no looping hearts!)
    const step = (this.caressStreak - 1) % 4;
    let acutePreset: MiExpressionPresetId = 'gentle_smile';
    let handPose: MiHandPoseId = 'hands_rest';
    let lingeringPreset: MiExpressionPresetId = 'soft_content';

    if (emotionHint === 'sleepy') {
      acutePreset = 'sleepy_heavy';
      lingeringPreset = 'sleepy_heavy';
      handPose = 'hands_rest';
      this.lingeringCategory = 'sleepy';
    } else if (step === 0 || (emotionHint === 'shy' && step === 1)) {
      acutePreset = 'shy_avert';
      lingeringPreset = 'shy_avert';
      handPose = 'hands_shy_fidget';
      this.lingeringCategory = 'shy';
    } else if (step === 1) {
      acutePreset = 'gentle_smile';
      lingeringPreset = 'gentle_smile';
      handPose = 'hands_rest';
      this.lingeringCategory = 'warm';
    } else if (step === 2) {
      acutePreset = 'cozy_warm';
      lingeringPreset = 'soft_content';
      handPose = 'hands_rest';
      this.lingeringCategory = 'warm';
    } else {
      acutePreset = 'flustered_blush';
      lingeringPreset = 'shy_avert';
      handPose = 'hands_shy_fidget';
      this.lingeringCategory = 'shy';
    }

    const baseHoldSec = clamp(25 + this.caressStreak * 6, 25, 50);
    this.warmAfterglow = clamp(this.warmAfterglow + 0.24, 0.32, 0.92);
    this.lingeringMood = lingeringPreset;
    this.lingeringIntensity = clamp(0.42 + this.caressStreak * 0.1, 0.42, 0.78);
    this.lingeringBaseHoldSec = baseHoldSec;

    this.setAcuteReaction(acutePreset, 2400, handPose, 'heart', nowMs, true);
    this.emit(nowMs, true);

    return {
      resisted: false,
      reconciled: false,
      caressStreak: this.caressStreak,
      grudgeScore: this.grudgeScore,
      acutePreset,
      acuteDurationMs: 2400,
      lingeringPreset,
      handPose,
      heartsAllowed: true,
    };
  }

  /**
   * Apology reconciliation: melts grudgeScore strongly and visibly softens her expression.
   */
  public recordApology(nowMs = Date.now()): ReconciliationOutcome {
    const prev = this.grudgeScore;
    const wasGrudging = prev >= 0.18 || this.recentPokeCount >= 2;

    if (prev > 0.72) {
      // Huge grudge melts most of the way into bashful tsundere forgiveness
      this.grudgeScore = clamp(prev - 0.58, 0, 0.28);
    } else {
      this.grudgeScore = 0;
    }

    const fullyForgiven = this.grudgeScore < 0.18;
    if (fullyForgiven) {
      this.grudgeScore = 0;
      this.recentPokeCount = 0;
      this.pokeTimestamps.length = 0;
      this.sulkyResistConsumed = false;
    }

    const acutePreset: MiExpressionPresetId = fullyForgiven ? 'shy_avert' : 'soft_content';
    const lingeringPreset: MiExpressionPresetId = fullyForgiven ? 'soft_content' : 'shy_avert';
    const handPose: MiHandPoseId = fullyForgiven ? 'hands_shy_fidget' : 'hands_rest';

    this.lingeringCategory = fullyForgiven ? 'warm' : 'shy';
    this.lingeringMood = lingeringPreset;
    this.lingeringIntensity = wasGrudging ? 0.52 : 0.32;
    this.lingeringBaseHoldSec = 28;
    this.warmAfterglow = clamp(this.warmAfterglow + 0.28, 0.28, 0.75);

    this.setAcuteReaction(acutePreset, 3400, handPose, 'none', nowMs, true);
    this.emit(nowMs, true);

    return {
      wasGrudging,
      previousGrudge: prev,
      remainingGrudge: this.grudgeScore,
      fullyForgiven,
      acutePreset,
      lingeringPreset,
      handPose,
    };
  }

  /**
   * Pocket gift reconciliation & warm afterglow.
   */
  public recordGift(nowMs = Date.now()): ReconciliationOutcome {
    const prev = this.grudgeScore;
    const wasGrudging = prev >= 0.16;

    this.grudgeScore = clamp(prev - 0.52, 0, 1.0);
    const fullyForgiven = this.grudgeScore < 0.16;
    if (fullyForgiven) {
      this.grudgeScore = 0;
      this.recentPokeCount = 0;
      this.pokeTimestamps.length = 0;
      this.sulkyResistConsumed = false;
    }

    const acutePreset: MiExpressionPresetId = wasGrudging ? 'shy_avert' : 'gentle_smile';
    const lingeringPreset: MiExpressionPresetId = wasGrudging ? 'soft_content' : 'gentle_smile';
    const handPose: MiHandPoseId = wasGrudging ? 'hands_shy_fidget' : 'hands_rest';

    this.lingeringCategory = 'warm';
    this.lingeringMood = lingeringPreset;
    this.lingeringIntensity = 0.58;
    this.lingeringBaseHoldSec = 36;
    this.warmAfterglow = clamp(this.warmAfterglow + 0.34, 0.35, 0.88);

    this.setAcuteReaction(acutePreset, 3200, handPose, 'sparkle', nowMs, true);
    this.emit(nowMs, true);

    return {
      wasGrudging,
      previousGrudge: prev,
      remainingGrudge: this.grudgeScore,
      fullyForgiven,
      acutePreset,
      lingeringPreset,
      handPose,
    };
  }

  /**
   * Records emotional continuity from chat turns (both Built-In Responder and Slot 1 / Cloud LLM).
   * Respects active grudge so routine chat doesn't erase a deep sulk unless it's an apology/gift.
   */
  public recordDialogueTurn(params: {
    acutePreset: MiExpressionPresetId;
    category: LingeringCategory;
    handPose?: MiHandPoseId | null;
    emoteGlyph?: MiEmoteGlyphKind | null;
    acuteDurationMs?: number;
    intensity?: number;
    nowMs?: number;
    urgent?: boolean;
    escalateGrudge?: boolean;
  }): void {
    const nowMs = params.nowMs ?? Date.now();
    const acuteMs = clamp(params.acuteDurationMs ?? 3200, 1800, 4200);
    const intensity = clamp(params.intensity ?? 0.52, 0.2, 0.9);

    this.setAcuteReaction(
      params.acutePreset,
      acuteMs,
      params.handPose ?? null,
      params.emoteGlyph ?? null,
      nowMs,
      params.urgent !== false,
    );

    // If Mi has a strong grudge and this isn't explicitly warm/reconciling, preserve grudge continuity!
    if (this.grudgeScore >= 0.35 && params.category !== 'grudge') {
      // Gentle warm chat slightly softens grudge over time (-0.08), never erases immediately
      if (params.category === 'warm' || params.category === 'shy') {
        this.grudgeScore = clamp(this.grudgeScore - 0.08, 0, 1);
      }
      this.lingeringCategory = 'grudge';
      this.lingeringMood = this.resolveGrudgeStagePreset();
      this.lingeringIntensity = Math.max(this.lingeringIntensity, this.grudgeScore);
      this.emit(nowMs, true);
      return;
    }

    switch (params.category) {
      case 'warm':
        this.lingeringCategory = 'warm';
        this.lingeringMood = params.acutePreset === 'gentle_smile' ? 'gentle_smile' : 'soft_content';
        this.lingeringIntensity = Math.max(this.lingeringIntensity, intensity);
        this.lingeringBaseHoldSec = 36; // 25–50s range
        this.warmAfterglow = clamp(this.warmAfterglow + 0.2, 0.3, 0.85);
        break;
      case 'shy':
        this.lingeringCategory = 'shy';
        this.lingeringMood = 'shy_avert';
        this.lingeringIntensity = Math.max(this.lingeringIntensity, intensity);
        this.lingeringBaseHoldSec = 32;
        break;
      case 'playful':
        this.lingeringCategory = 'playful';
        this.lingeringMood = params.acutePreset === 'smug_cat' ? 'smug_cat' : 'playful_spark';
        this.lingeringIntensity = Math.max(this.lingeringIntensity, intensity);
        this.lingeringBaseHoldSec = 30; // 20–40s range
        break;
      case 'wistful':
        this.lingeringCategory = 'wistful';
        this.lingeringMood = 'lonely_wistful';
        this.lingeringIntensity = Math.max(this.lingeringIntensity, intensity);
        this.lingeringBaseHoldSec = 40; // 30–50s range
        break;
      case 'sleepy':
        this.lingeringCategory = 'sleepy';
        this.lingeringMood = params.acutePreset === 'daydreaming' ? 'daydreaming' : 'sleepy_heavy';
        this.lingeringIntensity = Math.max(this.lingeringIntensity, intensity);
        this.lingeringBaseHoldSec = 42;
        break;
      case 'grudge': {
        const nextGrudge = params.escalateGrudge
          ? Math.max(this.grudgeScore + 0.16, intensity * 0.72)
          : Math.max(this.grudgeScore, intensity * 0.72);
        this.grudgeScore = clamp(nextGrudge, 0, 1);
        this.grudgePeak = Math.max(this.grudgePeak, this.grudgeScore);
        this.grudgeBaseHoldSec = clamp(40 + this.grudgeScore * 45, 40, 85);
        this.lingeringCategory = 'grudge';
        this.lingeringMood = this.resolveGrudgeStagePreset();
        this.lingeringIntensity = Math.max(this.lingeringIntensity, this.grudgeScore);
        this.lingeringBaseHoldSec = this.grudgeBaseHoldSec;
        break;
      }
      case 'curious':
        this.lingeringCategory = 'curious';
        this.lingeringMood = 'curious_headtilt';
        this.lingeringIntensity = Math.max(this.lingeringIntensity, Math.min(0.45, intensity));
        this.lingeringBaseHoldSec = 24;
        break;
      default:
        break;
    }

    this.emit(nowMs, true);
  }

  public setAcuteReaction(
    preset: MiExpressionPresetId,
    durationMs: number,
    handPose: MiHandPoseId | null,
    emoteGlyph: MiEmoteGlyphKind | null,
    nowMs = Date.now(),
    urgent = true,
  ): void {
    this.acutePreset = preset;
    this.acuteExpiresAt = nowMs + clamp(durationMs, 1200, 5000);
    this.acuteHandPose = handPose;
    this.acuteEmoteGlyph = emoteGlyph;
    this.acuteUrgent = urgent;
  }

  /**
   * Advances emotional decay and resolves the effective facial expression with
   * anti-jitter dwell hysteresis. Zero heap allocations when `out` is reused.
   */
  public tick(
    dtSec: number,
    nowMs: number,
    restingBase: MiExpressionPresetId,
    isLateNight: boolean,
    out?: EffectiveEmotionResolution,
  ): EffectiveEmotionResolution {
    const res: EffectiveEmotionResolution = out ?? {
      preset: 'neutral',
      layer: 'resting',
      urgent: false,
      handPose: null,
      emoteGlyph: null,
      secondaryTint: null,
      secondaryWeight: 0,
      allowMicroHabits: true,
      isSharpFlinch: false,
    };

    const safeDt = Number.isFinite(dtSec) && dtSec > 0 ? Math.min(dtSec, 0.5) : 0;
    const pScale = this.getPersistenceScale();

    // 1. Decay Layer B grudge gradually through natural stages (never instant snap, never infinite lock!)
    //    Scaled live by Emotional Persistence slider (`pScale`).
    if (this.grudgeScore > 0 && safeDt > 0) {
      const effectiveHoldSec = Math.max(10, this.grudgeBaseHoldSec * pScale);
      const peak = Math.max(0.28, this.grudgePeak);
      const decayStep = (peak / effectiveHoldSec) * safeDt;
      this.grudgeScore = Math.max(0, this.grudgeScore - decayStep);
      if (this.grudgeScore < 0.04) {
        this.grudgeScore = 0;
        this.grudgePeak = 0;
        this.recentPokeCount = 0;
        this.pokeTimestamps.length = 0;
        this.sulkyResistConsumed = false;
        if (this.lingeringCategory === 'grudge') {
          this.lingeringCategory = 'neutral';
          this.lingeringMood = 'neutral';
          this.lingeringIntensity = 0;
        }
      } else if (this.lingeringCategory === 'grudge') {
        this.lingeringMood = this.resolveGrudgeStagePreset();
        this.lingeringIntensity = clamp(this.grudgeScore, 0, 1);
      }
    } else if (this.lingeringIntensity > 0 && safeDt > 0) {
      // Smooth decay for positive/playful/wistful/sleepy lingering moods
      const effectiveHoldSec = Math.max(10, this.lingeringBaseHoldSec * pScale);
      const decay = (1 / effectiveHoldSec) * safeDt;
      this.lingeringIntensity = Math.max(0, this.lingeringIntensity - decay);
      if (this.lingeringIntensity < 0.08) {
        this.lingeringIntensity = 0;
        this.lingeringCategory = 'neutral';
        this.lingeringMood = 'neutral';
      }
    }

    if (this.warmAfterglow > 0 && safeDt > 0) {
      this.warmAfterglow = Math.max(0, this.warmAfterglow - safeDt / Math.max(15, 42 * pScale));
    }

    // Gentle night-time dreamy lingering when totally calm (quiet daydream, NOT forced full sleep!)
    if (isLateNight && this.grudgeScore === 0 && this.lingeringIntensity < 0.15) {
      this.lingeringCategory = 'wistful';
      this.lingeringMood = 'daydreaming';
      this.lingeringIntensity = 0.22;
    }

    // 2. Determine raw desired expression from Layer A -> Layer B -> Resting
    let desiredPreset: MiExpressionPresetId = restingBase;
    let desiredLayer: 'acute' | 'lingering' | 'resting' = 'resting';
    let urgent = false;
    let desiredHandPose: MiHandPoseId | null = null;
    let desiredEmote: MiEmoteGlyphKind | null = null;

    if (this.acutePreset !== null && nowMs < this.acuteExpiresAt) {
      desiredPreset = this.acutePreset;
      desiredLayer = 'acute';
      urgent = this.acuteUrgent;
      desiredHandPose = this.acuteHandPose;
      desiredEmote = this.acuteEmoteGlyph;
    } else {
      if (this.acutePreset !== null && nowMs >= this.acuteExpiresAt) {
        this.acutePreset = null;
        this.acuteHandPose = null;
        this.acuteEmoteGlyph = null;
        this.acuteUrgent = false;
      }

      if (this.grudgeScore >= 0.12) {
        desiredPreset = this.resolveGrudgeStagePreset();
        desiredLayer = 'lingering';
        desiredHandPose = this.resolveGrudgeHandPose();
        desiredEmote = null; // No permanent anger vein looping — face & posture carry the sulk!
      } else if (this.lingeringIntensity >= 0.18 && this.lingeringMood !== 'neutral') {
        desiredPreset = this.lingeringMood;
        desiredLayer = 'lingering';
        desiredHandPose = 'hands_rest'; // Calm lingering states ALWAYS relax hands at sides
        desiredEmote = null;
      }
    }

    // 3. Enforce Anti-Jitter Minimum Dwell Hysteresis (>= 2.4s default) on all non-urgent transitions
    const minDwellMs = this.getMinDwellSec() * 1000;
    const heldMs = nowMs - this.displayedSinceMs;

    if (desiredPreset === this.displayedPreset) {
      this.displayedLayer = desiredLayer;
      if (this.displayedSinceMs === 0) {
        this.displayedSinceMs = nowMs;
      }
      this.pendingPreset = null;
      this.pendingSinceMs = 0;
    } else if (urgent || this.displayedSinceMs === 0) {
      this.displayedPreset = desiredPreset;
      this.displayedLayer = desiredLayer;
      this.displayedSinceMs = nowMs;
      this.pendingPreset = null;
      this.pendingSinceMs = 0;
    } else {
      // Non-urgent transition: require minimum dwell time + brief stability (220ms)
      if (this.pendingPreset !== desiredPreset) {
        this.pendingPreset = desiredPreset;
        this.pendingSinceMs = nowMs;
      }
      const pendingMs = nowMs - this.pendingSinceMs;
      if (heldMs >= minDwellMs && pendingMs >= 220) {
        this.displayedPreset = desiredPreset;
        this.displayedLayer = desiredLayer;
        this.displayedSinceMs = nowMs;
        this.pendingPreset = null;
        this.pendingSinceMs = 0;
      }
    }

    res.preset = this.displayedPreset;
    res.layer = this.displayedLayer;
    res.urgent = urgent;
    res.handPose = desiredLayer === this.displayedLayer ? desiredHandPose : null;
    res.emoteGlyph = desiredLayer === 'acute' ? desiredEmote : null;

    // Blend genuine mixed emotional undertones (e.g. grudge + lingering warmth -> tsundere_avert,
    // high warmth + shy -> shy_avert, calm resting + residual grudge -> skeptical_squint)
    let secTint: MiExpressionPresetId | null = null;
    let secWeight = 0;
    if (this.displayedLayer === 'acute') {
      if (this.grudgeScore >= 0.32 && this.displayedPreset !== 'tsundere_avert' && this.displayedPreset !== 'pouty_cheeks') {
        secTint = 'pouty_cheeks';
        secWeight = clamp(this.grudgeScore * 0.36, 0.14, 0.34);
      } else if (this.warmAfterglow >= 0.34 && this.displayedPreset === 'startled_pinprick') {
        secTint = 'shy_avert';
        secWeight = 0.28;
      } else if (this.warmAfterglow >= 0.38 && (this.displayedPreset === 'pouty_cheeks' || this.displayedPreset === 'tsundere_avert')) {
        secTint = 'shy_avert';
        secWeight = clamp(this.warmAfterglow * 0.32, 0.16, 0.30);
      }
    } else if (this.displayedLayer === 'lingering') {
      if (this.lingeringCategory === 'grudge' && this.warmAfterglow >= 0.26) {
        secTint = 'shy_avert';
        secWeight = clamp(this.warmAfterglow * 0.34, 0.16, 0.32);
      } else if (this.lingeringCategory === 'warm') {
        if (this.displayedPreset !== 'soft_content') {
          secTint = 'soft_content';
          secWeight = clamp(this.lingeringIntensity * 0.28, 0.14, 0.26);
        } else if (this.warmAfterglow >= 0.24) {
          secTint = this.caressStreak >= 2 ? 'shy_avert' : 'gentle_smile';
          secWeight = clamp(this.warmAfterglow * 0.36, 0.14, 0.28);
        }
      } else if (this.lingeringCategory === 'shy') {
        secTint = this.warmAfterglow >= 0.24 ? 'soft_content' : 'lonely_wistful';
        secWeight = 0.20;
      }
    } else if (this.grudgeScore >= 0.10) {
      secTint = 'skeptical_squint';
      secWeight = clamp(this.grudgeScore * 0.65, 0.12, 0.28);
    } else if (this.warmAfterglow >= 0.16) {
      secTint = 'soft_content';
      secWeight = clamp(this.warmAfterglow * 0.35, 0.10, 0.22);
    }

    res.secondaryTint = secTint;
    res.secondaryWeight = secWeight;
    res.allowMicroHabits = this.allowIdleMicroHabits();
    res.isSharpFlinch = isSharpFlinchPreset(this.displayedPreset);

    this.emit(nowMs, false);
    return res;
  }

  private lastHugAtMs = 0;

  /**
   * Records a physical 3D Hug in Avatar Mode:
   * - If grudgeSoftened is true, softens grudgeScore by 0.45 and transitions cleanly into shy_avert afterglow.
   * - Otherwise builds a calm, decaying warm/shy lingering afterglow (no expression lock-in, no looping hearts).
   */
  public recordHug(opts: {
    grudgeSoftened?: boolean;
    isShyOrFirstPerson?: boolean;
    nowMs?: number;
  }): void {
    const nowMs = opts.nowMs ?? performance.now();
    this.lastHugAtMs = nowMs;
    this.recordSharedMoment('hug', Date.now());

    if (opts.grudgeSoftened && this.grudgeScore > 0) {
      this.grudgeScore = clamp(this.grudgeScore - 0.45, 0, 1);
      this.lingeringMood = 'shy_avert';
      this.lingeringCategory = 'shy';
      this.lingeringIntensity = Math.max(this.lingeringIntensity, 0.58);
      this.acutePreset = 'shy_avert';
      this.acuteHandPose = 'hands_hug_embrace';
      this.acuteEmoteGlyph = null;
      this.acuteUrgent = true;
      this.acuteExpiresAt = nowMs + 2200;
      this.emit(nowMs, true);
      return;
    }

    const afterglow: MiExpressionPresetId = opts.isShyOrFirstPerson ? 'shy_avert' : 'soft_content';
    this.lingeringMood = afterglow;
    this.lingeringCategory = opts.isShyOrFirstPerson ? 'shy' : 'warm';
    this.lingeringIntensity = Math.max(this.lingeringIntensity, 0.62);
    this.grudgeScore = clamp(this.grudgeScore - 0.18, 0, 1);
    this.emit(nowMs, true);
  }

  public getLastHugAtMs(): number {
    return this.lastHugAtMs;
  }

  /**
   * Concise structured live emotional header injected into Slot 1 LLM (`llama.cpp` & `LiteRT-LM`)
   * so Slot 1 stays strictly in character with Mi's live lingering mood, grudge, poke & hug memory.
   */
  public formatSlot1EmotionHeader(ctx: {
    affection: number;
    focusTarget?: string | null;
    weather?: string | null;
  }): string {
    const moodName = this.lingeringIntensity >= 0.14 ? this.lingeringMood : 'calm_neutral';
    const intensityStr = this.lingeringIntensity.toFixed(2);
    const grudgeStr = this.grudgeScore.toFixed(2);
    const affStr = clamp(ctx.affection, 0, 1).toFixed(2);
    const focus = (ctx.focusTarget || 'clearing').trim().slice(0, 32);
    const weather = (ctx.weather || 'breeze').trim().slice(0, 18);

    let directive = '';
    if (this.grudgeScore >= 0.4) {
      directive = ` Stay pouty/tsundere/guarded because user poked you ${this.recentPokeCount} times; do not act cheerful until apologized to.`;
    } else if (this.lingeringMood === 'sleepy_heavy' || this.lingeringMood === 'daydreaming') {
      directive = ' Speak drowsily and softly.';
    } else if (this.lingeringMood === 'shy_avert' || this.lingeringMood === 'flustered_blush') {
      directive = ' Speak bashfully and quietly.';
    } else if (this.lingeringMood === 'smug_cat' || this.lingeringMood === 'playful_spark') {
      directive = ' Speak dryly playful and lightly teasing.';
    } else if (this.lingeringMood === 'lonely_wistful') {
      directive = ' Speak softly and a little wistfully.';
    }

    const nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const hugSnippet =
      this.lastHugAtMs > 0 && nowMs - this.lastHugAtMs <= 90_000
        ? ` Just shared a warm hug (${Math.max(1, Math.round((nowMs - this.lastHugAtMs) / 1000))}s ago).`
        : '';
    const bondSnippet = ` | Bond: ${this.getBondLabel()} (${this.getSharedMomentsCount()} shared moments)`;
    return `Current mood: ${moodName} (intensity ${intensityStr}), Face: ${this.displayedPreset}, Grudge/Pokes: ${grudgeStr} (${this.recentPokeCount} recent pokes), Affection: ${affStr}${bondSnippet}, Looking at: ${focus}, Weather: ${weather}.${hugSnippet}${directive}`;
  }
}

export const miEmotionState = new MiEmotionStateEngine();

export function useEmotionStateSnapshot(): EmotionStateSnapshot {
  return useSyncExternalStore(
    (cb) => miEmotionState.subscribe(cb),
    () => miEmotionState.getSnapshot(),
    () => miEmotionState.getSnapshot(),
  );
}

export function useLiveSyncedMood(): LiveSyncedMoodSnapshot {
  return useSyncExternalStore(
    (cb) => miEmotionState.subscribeLiveMood(cb),
    () => miEmotionState.getLiveSyncedMood(),
    () => miEmotionState.getLiveSyncedMood(),
  );
}
